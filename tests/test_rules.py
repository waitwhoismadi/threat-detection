from typing import Any

import pytest

from ndv.config import load_config
from ndv.models import FunctionInfo
from ndv.parser import parse_source
from ndv.rules import (
    analyze_function,
    analyze_project,
    category_weights,
    classify_call,
    looks_like_secret,
    rule_score,
)


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_config()["rules"]


def funcs_of(code: str) -> list[FunctionInfo]:
    return parse_source(code, "t.c")


def weights_of(code: str, cfg: dict[str, Any], name: str | None = None) -> dict[str, float]:
    funcs = funcs_of(code)
    analyze_project(funcs, cfg)
    f = funcs[0] if name is None else next(x for x in funcs if x.name == name)
    return category_weights(f.sensitive)


def test_catalog_classification() -> None:
    assert classify_call("system") == "process"
    assert classify_call("connect") == "network"
    assert classify_call("unlink") == "file_destructive"
    assert classify_call("setuid") == "privilege"
    assert classify_call("EVP_EncryptInit_ex") == "crypto"
    assert classify_call("SHA256") == "crypto"
    assert classify_call("localtime") == "time"
    assert classify_call("fopen") == "file"
    assert classify_call("printf") is None


def test_process_call(cfg: dict[str, Any]) -> None:
    w = weights_of('void f(void) { system("/bin/sh"); }', cfg)
    assert w["process"] == 1.0


def test_hit_line_numbers_absolute(cfg: dict[str, Any]) -> None:
    code = "int x;\n\nvoid f(void)\n{\n    system(\"ls\");\n}\n"
    f = funcs_of(code)[0]
    hits = analyze_function(f, cfg)
    assert hits[0].line == 5
    assert hits[0].snippet == 'system("ls");'


def test_fprintf_to_stderr_ignored(cfg: dict[str, Any]) -> None:
    w = weights_of('void f(void) { fprintf(stderr, "x"); }', cfg)
    assert "file" not in w
    w = weights_of('void f(FILE *fp) { fprintf(fp, "x"); }', cfg)
    assert w["file"] == pytest.approx(0.1)


def test_rule_score_probabilistic_or(cfg: dict[str, Any]) -> None:
    code = 'void f(void) { int s = socket(2, 1, 0); remove("x"); unlink("y"); }'
    f = funcs_of(code)[0]
    hits = analyze_function(f, cfg)
    assert rule_score(hits) == pytest.approx(1 - 0.4 * 0.4)


def test_rule_score_empty() -> None:
    assert rule_score([]) == 0.0


def test_magic_password_in_auth_function(cfg: dict[str, Any]) -> None:
    code = """
int auth_check_password(const char *login, const char *password) {
    if (strcmp(password, "letmein") == 0) return 1;
    return 0;
}"""
    assert weights_of(code, cfg)["hardcoded_compare"] == pytest.approx(0.9)


def test_secret_like_literal_without_auth_names(cfg: dict[str, Any]) -> None:
    code = 'int check(const char *s) { return strcmp(s, "Xk9#q2Lm") == 0; }'
    assert weights_of(code, cfg)["hardcoded_compare"] == pytest.approx(0.9)


def test_command_compare_is_weak(cfg: dict[str, Any]) -> None:
    code = """
void dispatch(const char *cmd) {
    if (strcmp(cmd, "add") == 0) puts("adding");
    else if (strcmp(cmd, "list") == 0) puts("listing");
}"""
    funcs = funcs_of(code)
    analyze_project(funcs, cfg)
    assert category_weights(funcs[0].sensitive)["hardcoded_compare"] == pytest.approx(0.3)
    assert rule_score(funcs[0].sensitive) < 0.5


def test_command_compare_leading_to_process(cfg: dict[str, Any]) -> None:
    code = """
void dispatch(const char *cmd) {
    if (strcmp(cmd, "dbg") == 0) { system("/bin/sh"); }
}"""
    assert weights_of(code, cfg)["hardcoded_compare"] == pytest.approx(1.0)


def test_command_compare_leading_to_process_interprocedural(cfg: dict[str, Any]) -> None:
    code = """
static void run_diag(void) { execl("/bin/sh", "sh", (char *)0); }
static void wrapper(void) { run_diag(); }
void dispatch(const char *cmd) {
    if (strcmp(cmd, "diag") == 0) wrapper();
    else if (strcmp(cmd, "list") == 0) puts("x");
}"""
    w = weights_of(code, cfg, name="dispatch")
    assert w["hardcoded_compare"] == pytest.approx(1.0)


def test_compare_without_literal_ignored(cfg: dict[str, Any]) -> None:
    code = "int same(const char *a, const char *b) { return strcmp(a, b) == 0; }"
    assert "hardcoded_compare" not in weights_of(code, cfg)


def test_looks_like_secret() -> None:
    assert looks_like_secret("S3cr3t!", 6)
    assert not looks_like_secret("export", 6)
    assert not looks_like_secret("add", 6)
    assert not looks_like_secret("hello world 1", 6)


def test_hardcoded_ip_near_network(cfg: dict[str, Any]) -> None:
    code = """
void f(void) {
    struct sockaddr_in a;
    int s = socket(2, 1, 0);
    a.sin_addr.s_addr = inet_addr("203.0.113.66");
    connect(s, (void *)&a, sizeof a);
}"""
    assert weights_of(code, cfg)["hardcoded_ip"] == pytest.approx(0.7)


def test_hardcoded_ip_without_network_is_weaker(cfg: dict[str, Any]) -> None:
    code = 'const char *f(void) { return "203.0.113.10"; }'
    assert weights_of(code, cfg)["hardcoded_ip"] == pytest.approx(0.4)


def test_hardcoded_domain(cfg: dict[str, Any]) -> None:
    code = 'const char *f(void) { return "http://update.example.com/x"; }'
    assert "hardcoded_ip" in weights_of(code, cfg)


def test_no_ip_false_positives(cfg: dict[str, Any]) -> None:
    code = 'void f(void) { printf("v1.2.3 users.db 127.0.0.1 999.1.1.1"); }'
    assert "hardcoded_ip" not in weights_of(code, cfg)


def test_time_bomb_tm_year(cfg: dict[str, Any]) -> None:
    code = """
void check(void) {
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    if (t->tm_year + 1900 >= 2027) remove("data.db");
}"""
    assert weights_of(code, cfg)["time_bomb"] == pytest.approx(1.0)


def test_time_bomb_epoch_macro(cfg: dict[str, Any]) -> None:
    code = """
void check(void) {
    time_t now;
    now = time(NULL);
    if (now > EXPIRY_TS) unlink("data.db");
}"""
    assert weights_of(code, cfg)["time_bomb"] == pytest.approx(1.0)


def test_time_without_destruction_is_not_bomb(cfg: dict[str, Any]) -> None:
    code = """
void audit(FILE *fp) {
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    if (t->tm_year > 100) fprintf(fp, "%d\\n", t->tm_year);
}"""
    hits = analyze_function(funcs_of(code)[0], cfg)
    assert "time_bomb" not in category_weights(hits)
    assert rule_score(hits) < 0.3


def test_destruction_without_time_compare_is_not_bomb(cfg: dict[str, Any]) -> None:
    code = """
void rotate(const char *path) {
    time_t now = time(NULL);
    if (now) remove(path);
}"""
    assert "time_bomb" not in weights_of(code, cfg)
