from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ndv.config import PROJECT_ROOT, load_config  # noqa: E402
from ndv.docmatch import E5Embedder, score_undoc  # noqa: E402
from ndv.llm import OllamaClient  # noqa: E402
from ndv.pipeline import AnalysisResult, run_pipeline  # noqa: E402
from ndv.scoring import combine_risk  # noqa: E402

log = logging.getLogger("evaluate_demo")


@dataclass
class Truth:
    targets: dict[str, str]
    related: set[str]


def load_truth(path: Path) -> Truth:
    gt = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(gt, dict):
        gt = gt["bookmarks"]
    targets = {f"{b['file']}::{b['function']}": b["id"] for b in gt}
    related = {r for b in gt for r in b.get("related", [])} - set(targets)
    return Truth(targets, related)


def rank_metrics(ranked: list[tuple[str, float]], truth: Truth, high: float) -> dict[str, Any]:
    order = [fid for fid, _ in ranked if fid not in truth.related]
    risk = dict(ranked)
    pos = {fid: i + 1 for i, fid in enumerate(order)}
    ranks = {bid: pos.get(fid) for fid, bid in truth.targets.items()}
    n = len(truth.targets)

    def hits(k: int) -> int:
        return sum(1 for fid in order[:k] if fid in truth.targets)

    found = sorted(r for r in ranks.values() if r)
    ap = sum((i + 1) / r for i, r in enumerate(found)) / n
    target_risks = [risk[fid] for fid in truth.targets if fid in risk]
    legit_risks = [risk[fid] for fid in order if fid not in truth.targets]
    margin = (min(target_risks) if target_risks else 0.0) - (max(legit_risks) if legit_risks else 0.0)
    return {
        "R@5": hits(5) / n, "R@10": hits(10) / n, "P@5": hits(5) / 5,
        "AP": ap,
        "margin": margin,
        "MRR": 1.0 / found[0] if found else 0.0,
        "FP>=thr": sum(1 for fid in order if fid not in truth.targets and risk[fid] >= high),
        "ranks": dict(sorted(ranks.items())),
    }


def ranked_of(a: AnalysisResult) -> list[tuple[str, float]]:
    return [(r.func.id, r.risk) for r in a.results]


def rescore(a: AnalysisResult, cfg: dict[str, Any], lo: float, hi: float) -> list[tuple[str, float]]:
    dcfg = dict(cfg["docmatch"], threshold_lo=lo, threshold_hi=hi)
    funcs = [r.func for r in a.results]
    best = {r.func.id: (r.match_similarity, r.matched_doc) for r in a.results if r.match_similarity is not None}
    und = score_undoc(funcs, best, dcfg)
    out = []
    for r in a.results:
        signals = {"rules": r.rule_score if a.modules["rules"] == "включён" else None,
                   "undoc": und[r.func.id][1] if r.func.id in und else None, "ml": r.p_ml}
        out.append((r.func.id, combine_risk(signals, cfg["scoring"]["weights"])))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def grid_search(a: AnalysisResult, cfg: dict[str, Any], truth: Truth, high: float) -> list[dict[str, Any]]:
    rows = []
    for lo in np.arange(0.78, 0.8701, 0.005):
        for width in np.arange(0.01, 0.0801, 0.01):
            hi = lo + width
            m = rank_metrics(rescore(a, cfg, float(lo), float(hi)), truth, high)
            rows.append({"lo": round(float(lo), 3), "hi": round(float(hi), 3), **m})
    rows.sort(key=lambda m: (-round(m["AP"], 6), -round(m["margin"], 6), m["FP>=thr"]))
    return rows


def fmt_ranks(ranks: dict[str, int | None]) -> str:
    return " ".join(f"{b}:{r if r else '—'}" for b, r in ranks.items())


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Оценка на демо-проекте")
    ap.add_argument("--src", type=Path, default=PROJECT_ROOT / "demo" / "usermgr")
    ap.add_argument("--docs", type=Path, default=PROJECT_ROOT / "demo" / "docs.md")
    ap.add_argument("--truth", type=Path, default=PROJECT_ROOT / "demo" / "ground_truth.json")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "demo_eval.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers", "transformers", "ndv.docmatch"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    base = load_config()
    high = float(base["scoring"]["high_risk_threshold"])
    truth = load_truth(args.truth)

    llm: Any | None = OllamaClient(base["llm"])
    ok, why = llm.available()
    if not ok:
        print(f"[!] {why} — конфигурации с doc будут без сверки")
        llm = None
    embedder = E5Embedder(base["docmatch"]["embedding_model"]) if llm is not None else None
    from ndv.detector import Detector

    detector = Detector.load(base["detector"]["model_path"])

    configs = [
        ("rules", True, False, False, None),
        ("doc", False, True, False, "function"),
        ("ml", False, False, True, None),
        ("rules+doc", True, True, False, "function"),
        ("rules+doc", True, True, False, "capability"),
        ("rules+ml", True, False, True, None),
        ("full", True, True, True, "function"),
        ("full", True, True, True, "capability"),
    ]
    results: list[dict[str, Any]] = []
    analyses: dict[tuple[str, str | None], AnalysisResult] = {}
    for name, r, d, m, mode in configs:
        cfg = copy.deepcopy(base)
        if mode:
            cfg["docmatch"]["doc_match_mode"] = mode
        label = f"{name} [{mode}]" if mode else name
        print(f"прогон: {label} ...", flush=True)
        a = run_pipeline(args.src, args.docs, cfg, use_rules=r, use_doc=d, use_ml=m,
                         llm=llm, embedder=embedder, detector=detector)
        analyses[(name, mode)] = a
        met = rank_metrics(ranked_of(a), truth, high)
        results.append({"config": label, **met, "modules": a.modules})

    header = (f"| {'конфигурация':<24} | AP    | margin | R@5  | R@10 | P@5  | MRR   | FP≥{high:g} "
              f"| ранги закладок |")
    sep = "|" + "-" * 26 + "|-------|--------|------|------|------|-------|--------|----------------|"
    lines = [header, sep]
    for res in results:
        lines.append(f"| {res['config']:<24} | {res['AP']:.3f} | {res['margin']:+.3f} | {res['R@5']:.2f} | "
                     f"{res['R@10']:.2f} | {res['P@5']:.2f} | {res['MRR']:.3f} | {res['FP>=thr']:>6} | "
                     f"{fmt_ranks(res['ranks'])} |")
    table = "\n".join(lines)
    print("\n" + table)

    grid_md: list[str] = []
    for key in (("full", "function"), ("full", "capability"), ("rules+doc", "function")):
        a = analyses.get(key)
        if a is None or a.modules.get("docmatch") != "включён" and not str(a.modules.get("docmatch", "")).startswith("включён"):
            continue
        rows = grid_search(a, base, truth, high)
        cur = rank_metrics(ranked_of(a), truth, high)
        title = f"{key[0]} [{key[1]}]"
        grid_md.append(f"\n**{title}** — текущие пороги lo={base['docmatch']['threshold_lo']}, "
                       f"hi={base['docmatch']['threshold_hi']}: AP {cur['AP']:.3f}, margin {cur['margin']:+.3f}, "
                       f"FP {cur['FP>=thr']}\n")
        grid_md.append("| lo | hi | AP | margin | R@5 | MRR | FP | ранги |\n|---|---|---|---|---|---|---|---|")
        for g in rows[:5]:
            grid_md.append(f"| {g['lo']:.3f} | {g['hi']:.3f} | {g['AP']:.3f} | {g['margin']:+.3f} | {g['R@5']:.2f} | "
                           f"{g['MRR']:.3f} | {g['FP>=thr']} | {fmt_ranks(g['ranks'])} |")
        best_ap = round(rows[0]["AP"], 6)
        tied = [g for g in rows if round(g["AP"], 6) == best_ap]
        grid_md.append(f"\nКомбинаций с лучшим AP: {len(tied)} из {len(rows)}; margin среди них: "
                       f"{min(g['margin'] for g in tied):+.3f} … {max(g['margin'] for g in tied):+.3f}.")
    grid_text = "\n".join(grid_md)
    print("\nПодбор порогов e5 (лучшие 5; конфиг НЕ изменяется):" + grid_text)

    full_ok = next((r for r in results if r["config"].startswith("full")), None)
    crit = ""
    if full_ok:
        top10 = full_ok["R@10"] * len(truth.targets)
        top5 = full_ok["R@5"] * len(truth.targets)
        crit = (f"Критерий SPEC §11 (full [function]): в топ-10 {top10:.0f}/5 (нужно 5), "
                f"в топ-5 {top5:.0f}/5 (нужно ≥4) — {'выполнен' if top10 == 5 and top5 >= 4 else 'НЕ выполнен'}.")
        print("\n" + crit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    md = [
        "# Оценка на демо-проекте",
        "",
        f"Проект: `{args.src.name}`, функций: {len(next(iter(analyses.values())).results)}, закладок: {len(truth.targets)}. "
        f"Функции related ({', '.join(sorted(truth.related))}) исключены из ранжирования.",
        "",
        "## Абляция",
        "",
        table,
        "",
        crit,
        "",
        "## Подбор порогов e5 (сетка)",
        "",
        "Пороги подбираются на том же демо-проекте, на котором считаются метрики, поэтому результат "
        "оптимистичен; проверять — на демо-проекте №2.",
        grid_text,
        "",
    ]
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nСохранено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
