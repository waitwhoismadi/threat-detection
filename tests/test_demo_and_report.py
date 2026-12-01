import json
from pathlib import Path

import pytest

from ndv.config import PROJECT_ROOT, load_config
from ndv.parser import parse_project
from ndv.pipeline import run_pipeline
from ndv.report import write_report
from ndv.scoring import combine_risk, effective_weights

DEMO = PROJECT_ROOT / "demo"


def test_ground_truth_matches_sources() -> None:
    gt = json.loads((DEMO / "ground_truth.json").read_text(encoding="utf-8"))
    funcs = {(f.file, f.name): f for f in parse_project(DEMO / "usermgr")}
    assert len(gt) == 5
    for b in gt:
        f = funcs[(b["file"], b["function"])]
        lo, hi = b["lines"]
        assert f.start_line <= lo <= hi <= f.end_line, b["id"]
        for rel in b.get("related", []):
            rel_file, rel_name = rel.split("::")
            caller = funcs[(rel_file, rel_name)]
            assert b["function"] in caller.calls, (b["id"], rel)


def test_demo_has_no_revealing_comments() -> None:
    for p in (DEMO / "usermgr").glob("*.[ch]"):
        text = p.read_text(encoding="utf-8")
        assert "//" not in text and "/*" not in text, p.name


def test_demo_addresses_in_test_net_3() -> None:
    import re
    for p in (DEMO / "usermgr").glob("*.c"):
        for ip in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", p.read_text(encoding="utf-8")):
            assert ip.startswith("203.0.113."), (p.name, ip)


def test_combine_risk_renormalizes() -> None:
    w = {"rules": 0.35, "undoc": 0.35, "ml": 0.30}
    assert combine_risk({"rules": 1.0, "undoc": None, "ml": None}, w) == pytest.approx(1.0)
    assert combine_risk({"rules": 1.0, "undoc": 0.0, "ml": None}, w) == pytest.approx(0.5)
    assert combine_risk({"rules": 0.5, "undoc": 0.5, "ml": 0.5}, w) == pytest.approx(0.5)
    assert combine_risk({"rules": None, "undoc": None, "ml": None}, w) == 0.0
    assert effective_weights(["rules", "ml"], w) == pytest.approx({"rules": 0.35 / 0.65, "ml": 0.30 / 0.65})


def test_rules_only_pipeline_and_report(tmp_path: Path) -> None:
    cfg = load_config()
    analysis = run_pipeline(DEMO / "usermgr", None, cfg, use_doc=False, use_ml=False)
    risks = [r.risk for r in analysis.results]
    assert risks == sorted(risks, reverse=True)
    html, js = write_report(analysis, cfg, tmp_path / "r.html")
    text = html.read_text(encoding="utf-8")
    assert "diag_selftest" in text and "<details>" in text
    data = json.loads(js.read_text(encoding="utf-8"))
    assert len(data["results"]) == len(analysis.results)
