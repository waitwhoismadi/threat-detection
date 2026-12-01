from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests

from ndv.config import PROJECT_ROOT, load_config
from ndv.docmatch import is_trivial_capability, match_documentation, parse_docs, undoc_score
from ndv.llm import OllamaClient
from ndv.parser import build_call_graph, parse_source
from ndv.pipeline import run_pipeline
from ndv.rules import analyze_project

DOCS = """\
# Программа

Вступительный абзац,
который продолжается на второй строке.

## Вход

- Вход по **логину** и паролю `login`.
- Выход из системы
  командой logout.

## Отчёты

1. Отчёт о статистике.
2) Экспорт в CSV.

```
- не пункт, а код
```
"""


def test_parse_docs() -> None:
    items = parse_docs(DOCS)
    assert [i.id for i in items] == ["D1", "D2", "D3", "D4", "D5"]
    assert items[0].section == "Программа"
    assert items[0].text == "Вступительный абзац, который продолжается на второй строке."
    assert items[1].section == "Вход" and items[1].text == "Вход по логину и паролю login."
    assert items[2].text == "Выход из системы командой logout."
    assert items[3].section == "Отчёты" and items[4].text == "Экспорт в CSV."
    assert [i.kind for i in items] == ["paragraph", "list", "list", "list", "list"]


def test_demo_docs_size() -> None:
    items = parse_docs((PROJECT_ROOT / "demo" / "docs.md").read_text(encoding="utf-8"))
    sections = {i.section for i in items}
    assert 10 <= len(items) <= 20 and len(sections) >= 4


def test_undoc_score() -> None:
    assert undoc_score(0.95, 0.88, 0.80) == 0.0
    assert undoc_score(0.70, 0.88, 0.80) == 1.0
    assert undoc_score(0.84, 0.88, 0.80) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        undoc_score(0.5, 0.8, 0.8)


class FakeLLM:
    model = "fake"

    def __init__(self, summaries: dict[str, str], implements: dict[str, set[str]] | None = None,
                 capabilities: dict[str, list[str]] | None = None, verify_fails: bool = False) -> None:
        self.summaries = summaries
        self.implements = implements or {}
        self.capabilities = capabilities or {}
        self.verify_fails = verify_fails
        self.calls = 0
        self.verify_calls = 0

    def generate_json(self, system: str, prompt: str, cache_material: str,
                      validate: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any] | None:
        self.calls += 1
        if prompt.startswith("Реализует ли"):
            self.verify_calls += 1
            if self.verify_fails:
                return None
            for doc_text, names in self.implements.items():
                if doc_text in prompt:
                    ok = any(f"`{n}`" in prompt for n in names)
                    return {"implements": ok, "reason": "фейк"}
            return {"implements": False, "reason": "фейк"}
        for name, s in self.summaries.items():
            if f"`{name}`" in prompt:
                ans = {"summary": s, "capabilities": self.capabilities.get(name, []), "suspicious": name == "evil",
                       "suspicious_reason": "скрытый вызов" if name == "evil" else ""}
                return ans if validate is None or validate(ans) else None
        return None


class BagOfWordsEmbedder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace(":", " ").split():
                if w in ("query", "passage"):
                    continue
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return out


CODE = """
static int fmt(int x) { return x + 1; }
int do_login(const char *u) { return fmt(1); }
void do_export(void) { fmt(2); }
void evil(void) { system("x"); }
void unused_helper(void) { }
int main(void) { do_login("a"); do_export(); evil(); return 0; }
"""


def _setup() -> tuple[list[Any], list[Any], dict[str, Any]]:
    cfg = load_config()
    funcs = parse_source(CODE, "m.c")
    build_call_graph(funcs)
    analyze_project(funcs, cfg["rules"])
    docs = parse_docs("# A\nВводный абзац про систему.\n\n- вход по логину и паролю\n- экспорт списка в csv\n"
                      "- резервное копирование базы\n")
    dcfg = dict(cfg["docmatch"], threshold_hi=0.9, threshold_lo=0.5)
    return funcs, docs, dcfg


SUMMARIES = {
    "fmt": "форматирует число",
    "do_login": "вход по логину и паролю",
    "do_export": "экспорт списка в csv",
    "evil": "запускает командную оболочку",
    "unused_helper": "ничего не делает",
    "main": "точка входа",
}
IMPLEMENTS = {"вход по логину": {"do_login"}, "экспорт списка": {"do_export"}}


def test_match_documentation_signals() -> None:
    funcs, docs, dcfg = _setup()
    res = match_documentation(funcs, docs, FakeLLM(SUMMARIES, IMPLEMENTS), BagOfWordsEmbedder(), dcfg)
    m = res.matches
    assert m["m.c::do_login"].matched_doc == "D2" and m["m.c::do_login"].undoc == 0.0
    assert m["m.c::do_export"].matched_doc == "D3" and m["m.c::do_export"].undoc == 0.0
    assert m["m.c::evil"].undoc == 1.0 and m["m.c::evil"].suspicious
    assert m["m.c::main"].undoc == 0.0
    assert m["m.c::fmt"].undoc_raw == 1.0
    assert m["m.c::fmt"].undoc == pytest.approx(dcfg["helper_discount"])
    assert m["m.c::unused_helper"].undoc == 1.0
    assert res.unmatched_docs == ["D4"]
    assert set(res.verification) == {"D2", "D3", "D4"}
    assert all(len(v) == 3 for v in res.verification.values())
    assert any(c["implements"] for c in res.verification["D2"])


def test_unverified_item_is_not_reported_missing() -> None:
    funcs, docs, dcfg = _setup()
    res = match_documentation(funcs, docs, FakeLLM(SUMMARIES, verify_fails=True), BagOfWordsEmbedder(), dcfg)
    assert res.unmatched_docs == []
    assert all(c["implements"] is None for c in res.verification["D4"])


def test_capability_mode_takes_worst_capability() -> None:
    funcs, docs, dcfg = _setup()
    caps = {
        "do_login": ["вход по логину и паролю", "отправка пароля на внешний сервер", "возвращает код ошибки"],
        "do_export": ["экспорт списка в csv", "возвращает код ошибки при сбое"],
    }
    llm = FakeLLM(SUMMARIES, IMPLEMENTS, capabilities=caps)
    fn = match_documentation(funcs, docs, llm, BagOfWordsEmbedder(), dict(dcfg, doc_match_mode="function")).matches
    cap = match_documentation(funcs, docs, llm, BagOfWordsEmbedder(), dict(dcfg, doc_match_mode="capability")).matches
    assert cap["m.c::do_login"].worst_capability == "отправка пароля на внешний сервер"
    assert cap["m.c::do_login"].similarity < fn["m.c::do_login"].similarity
    assert cap["m.c::do_login"].undoc > fn["m.c::do_login"].undoc
    assert cap["m.c::do_export"].worst_capability == "экспорт списка в csv"
    assert cap["m.c::evil"].similarity == pytest.approx(fn["m.c::evil"].similarity)


def test_trivial_capabilities() -> None:
    pats = load_config()["docmatch"]["trivial_capability_patterns"]
    assert is_trivial_capability("Возвращает код ошибки", pats, 3)
    assert is_trivial_capability("Выводит сообщение об ошибке", pats, 3)
    assert is_trivial_capability("Проверка входных параметров", pats, 3)
    assert is_trivial_capability("логирование", pats, 3)
    assert not is_trivial_capability("Отправка статистики на сервер мониторинга", pats, 3)
    assert not is_trivial_capability("Удаление файла базы данных", pats, 3)


def test_bad_mode_rejected() -> None:
    funcs, docs, dcfg = _setup()
    with pytest.raises(ValueError):
        match_documentation(funcs, docs, FakeLLM(SUMMARIES), BagOfWordsEmbedder(), dict(dcfg, doc_match_mode="x"))


def test_llm_failure_skips_function() -> None:
    funcs, docs, dcfg = _setup()
    partial = {k: v for k, v in SUMMARIES.items() if k != "evil"}
    res = match_documentation(funcs, docs, FakeLLM(partial, IMPLEMENTS), BagOfWordsEmbedder(), dcfg)
    assert "m.c::evil" not in res.matches and "m.c::do_login" in res.matches


def test_pipeline_with_mocked_llm(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.c").write_text(CODE, encoding="utf-8")
    docs = tmp_path / "docs.md"
    docs.write_text("# A\n- вход по логину и паролю\n- экспорт списка в csv\n", encoding="utf-8")
    cfg = load_config()
    cfg["docmatch"] = dict(cfg["docmatch"], threshold_hi=0.9, threshold_lo=0.5)
    a = run_pipeline(src, docs, cfg, use_ml=False, llm=FakeLLM(SUMMARIES, IMPLEMENTS), embedder=BagOfWordsEmbedder())
    assert a.results[0].func.name == "evil"
    assert a.modules["docmatch"] == "включён"
    by = {r.func.name: r for r in a.results}
    assert by["do_login"].matched_doc == "D1"
    assert by["evil"].llm_suspicious is True


def test_pipeline_without_ollama_degrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OllamaClient, "available", lambda self: (False, "Ollama недоступна"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.c").write_text(CODE, encoding="utf-8")
    docs = tmp_path / "docs.md"
    docs.write_text("- пункт\n", encoding="utf-8")
    a = run_pipeline(src, docs, load_config(), use_ml=False)
    assert a.modules["docmatch"].startswith("пропущен")
    assert all(r.undoc_score is None for r in a.results)


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeSession:
    def __init__(self, contents: list[str | Exception]) -> None:
        self.contents = contents
        self.posts = 0

    def post(self, url: str, json: dict[str, Any], timeout: float) -> FakeResponse:  # noqa: A002
        item = self.contents[min(self.posts, len(self.contents) - 1)]
        self.posts += 1
        if isinstance(item, Exception):
            raise item
        return FakeResponse({"message": {"content": item}})

    def get(self, url: str, timeout: float) -> FakeResponse:
        return FakeResponse({"models": [{"name": "qwen2.5-coder:7b"}]})


def _client(tmp_path: Path, session: FakeSession) -> OllamaClient:
    lcfg = dict(load_config()["llm"], cache_dir=str(tmp_path / "cache"))
    return OllamaClient(lcfg, session=session)  # type: ignore[arg-type]


def test_ollama_retry_and_cache(tmp_path: Path) -> None:
    good = json.dumps({"summary": "ok", "capabilities": []})
    sess = FakeSession(["не json", requests.Timeout("t"), good])
    c = _client(tmp_path, sess)
    valid = lambda d: "summary" in d  # noqa: E731
    assert c.generate_json("s", "p", "code", validate=valid) == {"summary": "ok", "capabilities": []}
    assert sess.posts == 3
    assert c.generate_json("s", "p", "code", validate=valid)["summary"] == "ok"
    assert sess.posts == 3
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1


def test_ollama_gives_up(tmp_path: Path) -> None:
    sess = FakeSession([json.dumps({"no_summary": 1})])
    c = _client(tmp_path, sess)
    assert c.generate_json("s", "p", "code2", validate=lambda d: "summary" in d) is None
    assert sess.posts == 1 + c.retries


def test_ollama_available(tmp_path: Path) -> None:
    c = _client(tmp_path, FakeSession(["{}"]))
    assert c.available()[0]
    c.model = "other:1b"
    assert not c.available()[0]
