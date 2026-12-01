from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ndv.models import DocItem, FunctionInfo, FunctionResult
from ndv.parser import parse_project
from ndv.rules import analyze_project, rule_reasons, rule_score
from ndv.scoring import combine_risk, effective_weights

log = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    project: str
    generated_at: str
    modules: dict[str, str]
    settings: dict[str, Any]
    weights: dict[str, float]
    results: list[FunctionResult]
    doc_items: list[DocItem] = field(default_factory=list)
    unmatched_docs: list[str] = field(default_factory=list)
    doc_verification: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def run_pipeline(
    src: Path,
    docs: Path | None,
    cfg: dict[str, Any],
    use_rules: bool = True,
    use_doc: bool = True,
    use_ml: bool = True,
    llm: Any | None = None,
    embedder: Any | None = None,
    detector: Any | None = None,
) -> AnalysisResult:
    src = Path(src)
    funcs: list[FunctionInfo] = parse_project(src)
    analyze_project(funcs, cfg["rules"])
    modules: dict[str, str] = {}
    settings: dict[str, Any] = {}

    rule_scores: dict[str, float | None] = {}
    for f in funcs:
        rule_scores[f.id] = rule_score(f.sensitive) if use_rules else None
    modules["rules"] = "включён" if use_rules else "отключён (флаг)"

    undoc: dict[str, float | None] = {f.id: None for f in funcs}
    doc_info: dict[str, dict[str, Any]] = {}
    doc_items: list[DocItem] = []
    unmatched: list[str] = []
    verification: dict[str, list[dict[str, Any]]] = {}
    if not use_doc:
        modules["docmatch"] = "отключён (флаг)"
    elif docs is None:
        modules["docmatch"] = "пропущен: не указана документация"
    else:
        dm = _run_docmatch(funcs, Path(docs), cfg, llm, embedder, modules, settings)
        if dm is not None:
            doc_items, unmatched, verification = dm.doc_items, dm.unmatched_docs, dm.verification
            for fid, m in dm.matches.items():
                undoc[fid] = m.undoc
                doc_info[fid] = {
                    "summary": m.summary, "capabilities": m.capabilities, "suspicious": m.suspicious,
                    "suspicious_reason": m.suspicious_reason, "matched_doc": m.matched_doc,
                    "similarity": m.similarity, "reasons": m.reasons,
                }

    p_ml: dict[str, float | None] = {f.id: None for f in funcs}
    if not use_ml:
        modules["ml"] = "отключён (флаг)"
    else:
        p_ml.update(_run_ml(funcs, cfg, detector, modules, settings))
    for f in funcs:
        p = p_ml[f.id]
        if p is not None and p >= 0.5:
            doc_info.setdefault(f.id, {}).setdefault("reasons", []).append(
                f"ML: код похож на закладки из Juliet (p_ml = {p:.2f})"
            )

    weights_cfg: dict[str, float] = cfg["scoring"]["weights"]
    available = [k for k, vals in (("rules", rule_scores), ("undoc", undoc), ("ml", p_ml))
                 if any(v is not None for v in vals.values())]
    results: list[FunctionResult] = []
    for f in funcs:
        signals = {"rules": rule_scores[f.id], "undoc": undoc[f.id], "ml": p_ml[f.id]}
        llm_w = float(cfg["scoring"].get("llm_suspicious_weight", 0.0))
        if llm_w > 0 and f.id in doc_info:
            signals["llm"] = 1.0 if doc_info[f.id].get("suspicious") else 0.0
        reasons = rule_reasons(f.sensitive, min_weight=0.2) if use_rules else []
        info = doc_info.get(f.id, {})
        reasons.extend(info.get("reasons", []))
        results.append(
            FunctionResult(
                func=f,
                rule_score=rule_scores[f.id] if rule_scores[f.id] is not None else 0.0,
                p_ml=p_ml[f.id],
                undoc_score=undoc[f.id],
                llm_summary=info.get("summary"),
                matched_doc=info.get("matched_doc"),
                match_similarity=info.get("similarity"),
                risk=combine_risk(signals, {**weights_cfg, "llm": llm_w}),
                reasons=reasons,
                llm_suspicious=info.get("suspicious"),
                llm_suspicious_reason=info.get("suspicious_reason"),
                llm_capabilities=info.get("capabilities", []),
            )
        )
    results.sort(key=lambda r: (-r.risk, r.func.id))
    return AnalysisResult(
        project=src.resolve().name,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        modules=modules,
        settings=settings,
        weights=effective_weights(available, weights_cfg),
        results=results,
        doc_items=doc_items,
        unmatched_docs=unmatched,
        doc_verification=verification,
    )


def _run_docmatch(
    funcs: list[FunctionInfo],
    docs: Path,
    cfg: dict[str, Any],
    llm: Any | None,
    embedder: Any | None,
    modules: dict[str, str],
    settings: dict[str, Any],
) -> Any | None:
    from ndv import docmatch
    from ndv.llm import OllamaClient

    dcfg, lcfg = cfg["docmatch"], cfg["llm"]
    settings["LLM"] = lcfg["model"]
    settings["эмбеддинги текста"] = dcfg["embedding_model"]
    settings["пороги e5 (lo / hi)"] = f'{dcfg["threshold_lo"]} / {dcfg["threshold_hi"]}'
    settings["режим сверки"] = dcfg.get("doc_match_mode", "function")
    if llm is None:
        client = OllamaClient(lcfg)
        ok, why = client.available()
        if not ok:
            log.warning("Сверка с документацией пропущена: %s", why)
            modules["docmatch"] = f"пропущен: {why}"
            return None
        llm = client
    if embedder is None:
        try:
            embedder = docmatch.E5Embedder(dcfg["embedding_model"])
        except Exception as exc:  # noqa: BLE001
            log.warning("Сверка с документацией пропущена: не загружена модель %s (%s)", dcfg["embedding_model"], exc)
            modules["docmatch"] = f"пропущен: не загружена модель {dcfg['embedding_model']}"
            return None
    doc_items = docmatch.parse_docs(docs.read_text(encoding="utf-8"))
    result = docmatch.match_documentation(
        funcs, doc_items, llm, embedder, dcfg, max_code_chars=int(lcfg.get("max_code_chars", 6000))
    )
    n_skip = len(funcs) - len(result.matches)
    modules["docmatch"] = "включён" + (f" (без описания LLM: {n_skip} функций)" if n_skip else "")
    return result


def _run_ml(
    funcs: list[FunctionInfo],
    cfg: dict[str, Any],
    detector: Any | None,
    modules: dict[str, str],
    settings: dict[str, Any],
) -> dict[str, float]:
    dcfg = cfg["detector"]
    if detector is None:
        from ndv.detector import Detector

        detector = Detector.load(dcfg["model_path"], batch_size=int(dcfg.get("batch_size", 16)))
        if detector is None:
            modules["ml"] = "пропущен: модель не обучена (scripts/train_detector.py)"
            return {}
    settings["эмбеддинги кода (ML)"] = getattr(detector, "embedding_model", "?")
    try:
        result = detector.predict(funcs)
    except Exception as exc:  # noqa: BLE001
        log.warning("ML-детектор не отработал: %s", exc)
        modules["ml"] = f"пропущен: ошибка ({exc.__class__.__name__})"
        return {}
    modules["ml"] = "включён"
    return result
