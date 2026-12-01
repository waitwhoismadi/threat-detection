from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ndv.config import PROJECT_ROOT
from ndv.pipeline import AnalysisResult

log = logging.getLogger(__name__)

TEMPLATE_DIR = PROJECT_ROOT / "templates"
TEMPLATE_NAME = "report.html.j2"


def to_json_dict(analysis: AnalysisResult) -> dict[str, Any]:
    return asdict(analysis)


def _code_lines(result: Any) -> list[dict[str, Any]]:
    f = result.func
    hit_lines: dict[int, list[str]] = {}
    for h in f.sensitive:
        if h.weight >= 0.2:
            hit_lines.setdefault(h.line, []).append(h.category)
    out = []
    for i, text in enumerate(f.code.splitlines()):
        ln = f.start_line + i
        out.append({"no": ln, "text": text, "hit": ln in hit_lines, "cats": ", ".join(hit_lines.get(ln, []))})
    return out


def build_context(analysis: AnalysisResult, cfg: dict[str, Any]) -> dict[str, Any]:
    high = float(cfg["scoring"]["high_risk_threshold"])
    top_n = int(cfg["report"]["top_n_summary"])
    doc_by_id = {d.id: d for d in analysis.doc_items}
    lo = float(cfg["docmatch"]["threshold_lo"])
    trace: list[dict[str, Any]] = []
    for d in analysis.doc_items:
        funcs = [
            {"name": r.func.name, "id": r.func.id, "sim": r.match_similarity}
            for r in analysis.results
            if r.matched_doc == d.id and r.match_similarity is not None and r.match_similarity >= lo
        ]
        funcs.sort(key=lambda x: -(x["sim"] or 0))
        checks = [
            dict(c, name=c["func_id"].split("::")[-1]) for c in analysis.doc_verification.get(d.id, [])
        ]
        trace.append({"doc": d, "funcs": funcs, "checks": checks})
    rows = []
    for idx, r in enumerate(analysis.results):
        rows.append({
            "rank": idx + 1,
            "r": r,
            "anchor": f"f{idx + 1}",
            "doc": doc_by_id.get(r.matched_doc) if r.matched_doc else None,
            "lines": _code_lines(r),
            "level": "high" if r.risk >= high else ("mid" if r.risk >= high / 2 else "low"),
        })
    return {
        "a": analysis,
        "rows": rows,
        "top": rows[:top_n],
        "n_high": sum(1 for r in analysis.results if r.risk >= high),
        "high": high,
        "trace": trace,
        "unmatched": [doc_by_id[i] for i in analysis.unmatched_docs if i in doc_by_id],
        "cfg": cfg,
    }


def render_html(analysis: AnalysisResult, cfg: dict[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["fmt"] = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"
    return env.get_template(TEMPLATE_NAME).render(**build_context(analysis, cfg))


def write_report(analysis: AnalysisResult, cfg: dict[str, Any], out: Path) -> tuple[Path, Path]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(analysis, cfg), encoding="utf-8")
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps(to_json_dict(analysis), ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Отчёт: %s, данные: %s", out, json_path)
    return out, json_path
