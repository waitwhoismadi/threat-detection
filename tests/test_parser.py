from pathlib import Path

from ndv.parser import build_call_graph, parse_project, parse_source, strip_comments

SRC = """\
#include <stdio.h>

static int helper(int x) { return x * 2; }

char *get_name(void) {
    return "alice";
}

int main(int argc, char **argv) {
    printf("%d\\n", helper(42));
    get_name();
    return 0;
}
"""


def test_functions_extracted() -> None:
    funcs = parse_source(SRC, "a.c")
    names = [f.name for f in funcs]
    assert names == ["helper", "get_name", "main"]
    main = funcs[2]
    assert main.id == "a.c::main"
    assert main.start_line == 9 and main.end_line == 13
    assert "printf" in main.calls and "helper" in main.calls
    assert "%d\\n" in main.string_literals
    assert "42" in main.numeric_literals


def test_pointer_return_name() -> None:
    funcs = parse_source(SRC, "a.c")
    assert funcs[1].name == "get_name"
    assert funcs[1].string_literals == ["alice"]


def test_call_graph() -> None:
    funcs = parse_source(SRC, "a.c")
    build_call_graph(funcs)
    by = {f.name: f for f in funcs}
    assert by["helper"].callers == ["a.c::main"]
    assert by["main"].callers == []


def test_broken_code_does_not_crash(tmp_path: Path) -> None:
    (tmp_path / "ok.c").write_text("int f(void) { return 1; }\n", encoding="utf-8")
    (tmp_path / "bad.c").write_text("int g(void) { return ( ; }\n}}}\n", encoding="utf-8")
    funcs = parse_project(tmp_path)
    assert any(f.name == "f" for f in funcs)


def test_strip_comments_keeps_strings() -> None:
    code = 'int f(void) { /* bad */ char *s = "/* not comment */"; // good\n return 0; }'
    out = strip_comments(code)
    assert "bad" not in out and "good" not in out
    assert '"/* not comment */"' in out
