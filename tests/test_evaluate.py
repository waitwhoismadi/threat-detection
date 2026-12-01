import importlib.util
import sys

import pytest

from ndv.config import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("evaluate_demo", PROJECT_ROOT / "scripts" / "evaluate_demo.py")
ev = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["evaluate_demo"] = ev
_spec.loader.exec_module(ev)  # type: ignore[union-attr]


def test_rank_metrics_with_related() -> None:
    truth = ev.Truth(targets={"a::x": "B1", "a::y": "B2"}, related={"a::caller"})
    ranked = [("a::caller", 0.99), ("a::x", 0.9), ("a::noise", 0.8), ("a::y", 0.4), ("a::z", 0.1)]
    m = ev.rank_metrics(ranked, truth, high=0.5)
    assert m["ranks"] == {"B1": 1, "B2": 3}
    assert m["R@5"] == 1.0 and m["P@5"] == pytest.approx(0.4)
    assert m["MRR"] == pytest.approx(1.0)
    assert m["AP"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert m["margin"] == pytest.approx(0.4 - 0.8)
    assert m["FP>=thr"] == 1


def test_perfect_separation_margin_positive() -> None:
    truth = ev.Truth(targets={"x": "B1", "y": "B2"}, related=set())
    m = ev.rank_metrics([("x", 0.9), ("y", 0.7), ("z", 0.3)], truth, high=0.5)
    assert m["AP"] == pytest.approx(1.0) and m["margin"] == pytest.approx(0.4)


def test_load_truth_dict_format(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "gt.json"
    p.write_text('{"bookmarks": [{"id": "C1", "file": "a.c", "function": "f", "lines": [1, 2],'
                 ' "related": ["a.c::g"]}], "declared_not_implemented": []}', encoding="utf-8")
    t = ev.load_truth(p)
    assert t.targets == {"a.c::f": "C1"} and t.related == {"a.c::g"}


def test_load_truth_demo() -> None:
    t = ev.load_truth(PROJECT_ROOT / "demo" / "ground_truth.json")
    assert len(t.targets) == 5
    assert "main.c::handle_command" in t.related
