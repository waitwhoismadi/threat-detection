from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from ndv.detector import Detector
from ndv.parser import parse_source


class KeywordEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, codes: Sequence[str]) -> np.ndarray:
        self.seen.extend(codes)
        return np.array([[1.0 if "system(" in c else 0.0, 1.0] for c in codes], dtype=np.float32)


def _bundle() -> dict:
    X = np.array([[1.0, 1.0], [0.0, 1.0]] * 10)
    y = np.array([1, 0] * 10)
    return {"classifier": LogisticRegression().fit(X, y), "embedding_model": "fake", "max_length": 64}


def test_predict_uses_normalized_code() -> None:
    funcs = parse_source('static void run(void) { /* x */ system("sh"); }\nint ok(void) { return 0; }\n', "a.c")
    emb = KeywordEmbedder()
    p = Detector(_bundle(), embedder=emb).predict(funcs)
    assert p["a.c::run"] > 0.5 > p["a.c::ok"]
    assert emb.seen[0].startswith("void func(void)") and "/*" not in emb.seen[0]


def test_load_missing_model_returns_none(tmp_path: Path) -> None:
    assert Detector.load(tmp_path / "nope.joblib") is None


def test_load_bundle(tmp_path: Path) -> None:
    path = tmp_path / "d.joblib"
    joblib.dump(_bundle(), path)
    det = Detector.load(path)
    assert det is not None and det.embedding_model == "fake"
