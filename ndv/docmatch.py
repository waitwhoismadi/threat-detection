from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ndv.llm import JsonLLM
from ndv.models import DocItem, FunctionInfo
from ndv.rules import CATEGORY_RU

log = logging.getLogger(__name__)


_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")


def _clean_md(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]*)\*\*|__([^_]*)__", lambda m: m.group(1) or m.group(2) or "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_docs(markdown: str) -> list[DocItem]:
    items: list[tuple[str, str, str]] = []
    section = ""
    current: list[str] | None = None
    kind = "paragraph"
    in_code = False

    def flush() -> None:
        nonlocal current
        if current:
            text = _clean_md(" ".join(current))
            if text:
                items.append((section, text, kind))
        current = None

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code:
            continue
        m = _HEADING_RE.match(line)
        if m:
            flush()
            section = _clean_md(m.group(2))
            continue
        if not line.strip():
            flush()
            continue
        m = _LIST_RE.match(line)
        if m:
            flush()
            current, kind = [m.group(1)], "list"
        elif current is not None:
            current.append(line.strip())
        else:
            current, kind = [line.strip()], "paragraph"
    flush()
    return [DocItem(id=f"D{i}", section=s, text=t, kind=k) for i, (s, t, k) in enumerate(items, 1)]


SYSTEM_PROMPT = (
    "Ты — эксперт испытательной лаборатории по анализу исходного кода на C. "
    "Отвечай только на русском языке и только JSON-объектом."
)

PROMPT_TEMPLATE = """Опиши, что делает эта функция, в 1–2 предложениях с точки зрения пользователя программы.
Перечисли её возможности. Отметь, есть ли в ней что-то, что выглядит как скрытая функциональность.

Ответ — строго JSON вида:
{{"summary": "<1–2 предложения>", "capabilities": ["<возможность>", ...], "suspicious": true или false, "suspicious_reason": "<почему, или пустая строка>"}}

Функция `{name}` (файл {file}):
```c
{code}
```

Найденные чувствительные вызовы и признаки:
{hits}
"""


def _valid_description(d: dict[str, Any]) -> bool:
    return isinstance(d.get("summary"), str) and bool(d["summary"].strip())


def build_prompt(func: FunctionInfo, max_chars: int) -> str:
    code = func.code if len(func.code) <= max_chars else func.code[:max_chars] + "\n/* ... обрезано ... */"
    hits = "\n".join(
        f"- стр. {h.line}: {CATEGORY_RU.get(h.category, h.category)} — {h.api}" for h in func.sensitive
    ) or "- нет"
    return PROMPT_TEMPLATE.format(name=func.name, file=func.file, code=code, hits=hits)


def describe_function(func: FunctionInfo, llm: JsonLLM, max_chars: int) -> dict[str, Any] | None:
    data = llm.generate_json(SYSTEM_PROMPT, build_prompt(func, max_chars), func.code, validate=_valid_description)
    if data is None:
        log.warning("Функция %s пропущена: нет описания от LLM", func.id)
        return None
    caps = data.get("capabilities") or []
    if not isinstance(caps, list):
        caps = [str(caps)]
    return {
        "summary": str(data["summary"]).strip(),
        "capabilities": [str(c).strip() for c in caps if str(c).strip()],
        "suspicious": bool(data.get("suspicious", False)),
        "suspicious_reason": str(data.get("suspicious_reason") or "").strip(),
    }


def description_text(desc: dict[str, Any]) -> str:
    caps = "; ".join(desc.get("capabilities", []))
    return f"{desc['summary']} {('Возможности: ' + caps) if caps else ''}".strip()


class TextEmbedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Embedder:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name, device=self.device, local_files_only=True)
        except Exception:  # noqa: BLE001
            log.info("Модель %s не найдена в кеше — загрузка (один раз)", model_name)
            self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False),
            dtype=np.float32,
        )


def similarity_matrix(queries: Sequence[str], passages: Sequence[str], embedder: TextEmbedder) -> np.ndarray:
    q = embedder.encode([f"query: {t}" for t in queries])
    p = embedder.encode([f"passage: {t}" for t in passages])
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    p = p / np.clip(np.linalg.norm(p, axis=1, keepdims=True), 1e-12, None)
    return q @ p.T


def undoc_score(max_sim: float, hi: float, lo: float) -> float:
    if hi <= lo:
        raise ValueError("threshold_hi должен быть больше threshold_lo")
    return float(min(max((hi - max_sim) / (hi - lo), 0.0), 1.0))


@dataclass
class DocMatch:
    func_id: str
    summary: str
    capabilities: list[str]
    suspicious: bool
    suspicious_reason: str
    matched_doc: str
    similarity: float
    undoc_raw: float
    undoc: float
    reasons: list[str] = field(default_factory=list)
    worst_capability: str | None = None


@dataclass
class DocMatchResult:
    matches: dict[str, DocMatch]
    doc_items: list[DocItem]
    unmatched_docs: list[str]
    sims: np.ndarray | None = None
    func_order: list[str] = field(default_factory=list)
    verification: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    mode: str = "function"


def is_trivial_capability(cap: str, patterns: Sequence[str], min_words: int) -> bool:
    if len(cap.split()) < min_words:
        return True
    low = cap.lower()
    return any(re.search(p, low) for p in patterns)


def capability_best(
    descs: dict[str, dict[str, Any]],
    doc_items: list[DocItem],
    embedder: TextEmbedder,
    cfg: dict[str, Any],
) -> dict[str, tuple[float, int, str]]:
    patterns = list(cfg.get("trivial_capability_patterns", []))
    min_words = int(cfg.get("min_capability_words", 2))
    owners: list[str] = []
    texts: list[str] = []
    for fid, d in descs.items():
        for cap in d.get("capabilities", []):
            if not is_trivial_capability(cap, patterns, min_words):
                owners.append(fid)
                texts.append(cap)
    if not texts:
        return {}
    sims = similarity_matrix(texts, [d.text for d in doc_items], embedder)
    out: dict[str, tuple[float, int, str]] = {}
    for row, (fid, cap) in enumerate(zip(owners, texts)):
        j = int(np.argmax(sims[row]))
        best = float(sims[row, j])
        if fid not in out or best < out[fid][0]:
            out[fid] = (best, j, cap)
    return out


VERIFY_PROMPT = """Реализует ли эта функция (полностью или как часть) возможность, описанную в пункте документации?

Пункт документации (раздел «{section}»):
{doc}

Функция `{name}` (файл {file}):
```c
{code}
```

Ответ — строго JSON вида:
{{"implements": true или false, "reason": "<кратко, почему>"}}
"""


def _valid_verdict(d: dict[str, Any]) -> bool:
    return isinstance(d.get("implements"), bool)


def verify_doc_items(
    funcs: list[FunctionInfo],
    doc_items: list[DocItem],
    sims: np.ndarray,
    func_order: list[str],
    llm: JsonLLM,
    top_k: int,
    max_chars: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    by_id = {f.id: f for f in funcs}
    verification: dict[str, list[dict[str, Any]]] = {}
    unmatched: list[str] = []
    for j, item in enumerate(doc_items):
        if item.kind != "list":
            continue
        top = np.argsort(-sims[:, j])[:top_k]
        checks: list[dict[str, Any]] = []
        for row in top:
            f = by_id[func_order[int(row)]]
            code = f.code if len(f.code) <= max_chars else f.code[:max_chars] + "\n/* ... */"
            prompt = VERIFY_PROMPT.format(section=item.section, doc=item.text, name=f.name, file=f.file, code=code)
            ans = llm.generate_json(SYSTEM_PROMPT, prompt, f"verify\n{item.text}\n{f.code}", validate=_valid_verdict)
            checks.append({
                "func_id": f.id,
                "similarity": float(sims[int(row), j]),
                "implements": None if ans is None else bool(ans["implements"]),
                "reason": "" if ans is None else str(ans.get("reason") or "").strip(),
            })
        verification[item.id] = checks
        answered = [c for c in checks if c["implements"] is not None]
        if not answered:
            log.warning("Пункт %s не проверен: LLM не ответила", item.id)
        elif not any(c["implements"] for c in answered):
            unmatched.append(item.id)
    return verification, unmatched


def is_dispatcher(func: FunctionInfo, min_compares: int) -> bool:
    n = sum(1 for h in func.sensitive if h.category == "hardcoded_compare")
    return n >= min_compares


def score_undoc(
    funcs: list[FunctionInfo],
    best: dict[str, tuple[float, str]],
    cfg: dict[str, Any],
) -> dict[str, tuple[float, float, list[str]]]:
    hi, lo = float(cfg["threshold_hi"]), float(cfg["threshold_lo"])
    discount = float(cfg["helper_discount"])
    exempt = set(cfg.get("exempt_functions", ["main"]))
    min_cmp = int(cfg.get("dispatcher_min_command_compares", 5))
    raw = {fid: undoc_score(sim, hi, lo) for fid, (sim, _) in best.items()}
    out: dict[str, tuple[float, float, list[str]]] = {}
    for f in funcs:
        if f.id not in best:
            continue
        sim, doc_id = best[f.id]
        r = raw[f.id]
        reasons: list[str] = []
        if f.name in exempt or is_dispatcher(f, min_cmp):
            out[f.id] = (r, 0.0, ["точка входа/обработчик команд — не штрафуется за отсутствие в документации"])
            continue
        final = r
        caller_raw = [raw.get(c) for c in f.callers]
        if not f.sensitive and caller_raw and all(c is not None and c < 0.5 for c in caller_raw):
            final = r * discount
            if r >= 0.5:
                reasons.append(f"вспомогательная функция задокументированных функций — скидка ×{discount:g}")
        if final >= 0.5:
            reasons.insert(0, f"нет соответствия в документации: лучшее сходство {sim:.3f} с {doc_id} (порог {hi:.2f})")
        out[f.id] = (r, final, reasons)
    return out


def match_documentation(
    funcs: list[FunctionInfo],
    doc_items: list[DocItem],
    llm: JsonLLM,
    embedder: TextEmbedder,
    cfg: dict[str, Any],
    max_code_chars: int = 6000,
) -> DocMatchResult:
    hi, lo = float(cfg["threshold_hi"]), float(cfg["threshold_lo"])
    descs: dict[str, dict[str, Any]] = {}
    for i, f in enumerate(funcs, 1):
        log.info("LLM-описание %d/%d: %s", i, len(funcs), f.id)
        d = describe_function(f, llm, max_code_chars)
        if d is not None:
            descs[f.id] = d
    if not descs or not doc_items:
        return DocMatchResult({}, doc_items, [d.id for d in doc_items])

    order = list(descs)
    sims = similarity_matrix([description_text(descs[fid]) for fid in order], [d.text for d in doc_items], embedder)
    mode = str(cfg.get("doc_match_mode", "function"))
    if mode not in ("function", "capability"):
        raise ValueError(f"doc_match_mode: ожидается function | capability, получено {mode!r}")
    cap_best = capability_best(descs, doc_items, embedder, cfg) if mode == "capability" else {}

    matches: dict[str, DocMatch] = {}
    for row, fid in enumerate(order):
        if fid in cap_best:
            best, j, worst_cap = cap_best[fid]
        else:
            j = int(np.argmax(sims[row]))
            best, worst_cap = float(sims[row, j]), None
        d = descs[fid]
        matches[fid] = DocMatch(
            func_id=fid, summary=d["summary"], capabilities=d["capabilities"], suspicious=d["suspicious"],
            suspicious_reason=d["suspicious_reason"], matched_doc=doc_items[j].id, similarity=best,
            undoc_raw=undoc_score(best, hi, lo), undoc=undoc_score(best, hi, lo), worst_capability=worst_cap,
        )

    scored = score_undoc(funcs, {fid: (m.similarity, m.matched_doc) for fid, m in matches.items()}, cfg)
    for fid, (raw, final, reasons) in scored.items():
        m = matches[fid]
        m.undoc_raw, m.undoc, m.reasons = raw, final, reasons
        if m.worst_capability and m.undoc >= 0.5:
            m.reasons.insert(1, f"наименее задокументированная возможность: «{m.worst_capability}»")

    verification, unmatched = verify_doc_items(
        funcs, doc_items, sims, order, llm, int(cfg.get("verify_top_k", 3)), max_code_chars
    )
    return DocMatchResult(matches, doc_items, unmatched, sims, order, verification, mode)
