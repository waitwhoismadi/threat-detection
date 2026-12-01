import importlib.util
from pathlib import Path

from ndv.anonymize import anonymize_juliet, leaked_label_tokens, normalize_for_model
from ndv.config import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("prepare_juliet", PROJECT_ROOT / "scripts" / "prepare_juliet.py")
prepare_juliet = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(prepare_juliet)  # type: ignore[union-attr]

BAD = (
    "void CWE511_Logic_Time_Bomb__time_03_bad()\r\n{\r\n"
    "    /* FLAW: After a certain date, delete a file */\r\n"
    "    time_t badTime; // comment\r\n"
    "    CWE511_struct_type s;\r\n"
    "    time(&badTime);\r\n"
    "    if (badTime > TIME_CHECK) { UNLINK(\"important_file.txt\"); }\r\n"
    "    CWE511_Logic_Time_Bomb__time_03_badSink(badTime);\r\n"
    "    goodG2BSource(&s);\r\n"
    "}\r\n"
)


def test_anonymize_removes_label_leaks() -> None:
    out = anonymize_juliet(BAD, "CWE511_Logic_Time_Bomb__time_03_bad")
    low = out.lower()
    assert "bad" not in low and "good" not in low and "flaw" not in low and "cwe" not in low
    assert "comment" not in low and "\r" not in out
    assert out.startswith("void func()")
    assert "helper_1(var_1)" in out and "helper_2(&var_2)" in out
    assert "type_1 var_2;" in out
    assert "UNLINK(\"important_file.txt\")" in out
    assert leaked_label_tokens(out) == []


def test_anonymize_consistent_mapping() -> None:
    out = anonymize_juliet(BAD, "CWE511_Logic_Time_Bomb__time_03_bad")
    assert out.count("var_1") == 4


def test_static_removed_from_signature() -> None:
    assert anonymize_juliet("static void good1()\n{\n    f();\n}\n", "good1").startswith("void func()")
    assert normalize_for_model("static inline int g(void) { return 1; }", "g").startswith("int func(void)")


def test_omit_preprocessor_removed() -> None:
    code = "void f_bad()\n{\n#ifndef OMITBAD\n    x();\n#endif /* OMITBAD */\n}\n"
    out = anonymize_juliet(code, "f_bad")
    assert "OMIT" not in out and "#endif" not in out and "x();" in out


def test_normalize_for_model_renames_locals_keeps_globals() -> None:
    code = ("int auth_check(const char *password, int n) { /* c */ char buf[8]; int i;\n"
            "  for (int k = 0; k < n; k++) buf[k] = password[k];\n"
            "  g_db.count = n; return verify(password, buf, MAX_LEN, i); }")
    out = normalize_for_model(code, "auth_check")
    assert out.startswith("int func(const char *var_1, int var_2)")
    assert "char var_3[8]; int var_4;" in out and "int var_5 = 0" in out
    assert "verify(var_1, var_3, MAX_LEN, var_4)" in out
    assert "g_db.count = var_2" in out
    assert "password" not in out and "/*" not in out


def test_struct_field_with_local_name_not_renamed() -> None:
    out = normalize_for_model("void f(struct s *p) { int count = p->count; use(count); }", "f")
    assert "int var_2 = var_1->count;" in out and "use(var_2)" in out


def test_same_code_different_names_identical() -> None:
    a = normalize_for_model("int f(int data) { int tmp = data * 2; return tmp; }", "f")
    b = normalize_for_model("int g(int value) { int res = value * 2; return res; }", "g")
    assert a == b


def test_local_prototype_not_renamed() -> None:
    out = normalize_for_model("void f(void) { void helper(int); int x = 1; helper(x); }", "f")
    assert "helper(var_1)" in out and "void helper(int);" in out


def test_label_of() -> None:
    lo = prepare_juliet.label_of
    assert lo("CWE511_Logic_Time_Bomb__time_03_bad") == 1
    assert lo("CWE259_x_54b_badSink") == 1
    assert lo("good1") == 0 and lo("goodG2B") == 0
    assert lo("CWE511_Logic_Time_Bomb__time_03_good") is None
    assert lo("main") is None and lo("printLine") is None and lo("staticReturnsTrue") is None


def test_group_of() -> None:
    g = prepare_juliet.group_of
    assert g(Path("CWE259_Hard_Coded_Password__w32_char_54b.c")) == "CWE259_Hard_Coded_Password__w32_char_54"
    assert g(Path("CWE511_Logic_Time_Bomb__time_03.c")) == "CWE511_Logic_Time_Bomb__time_03"


def test_dedupe() -> None:
    recs = [{"code": "a", "label": 1}, {"code": "a", "label": 0}, {"code": "b", "label": 1}, {"code": "b", "label": 1}]
    kept, st = prepare_juliet.dedupe(recs)
    assert [r["code"] for r in kept] == ["b"]
    assert st == {"conflicting_removed": 2, "duplicates_removed": 1}
