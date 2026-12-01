from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ndv.anonymize import normalize_for_model
from ndv.config import PROJECT_ROOT
from ndv.models import FunctionInfo

log = logging.getLogger(__name__)


class Detector:
    def __init__(self, bundle: dict[str, Any], embedder: Any | None = None, batch_size: int = 16) -> None:
        self.classifier = bundle["classifier"]
        self.embedding_model: str = bundle["embedding_model"]
        self.max_length: int = int(bundle.get("max_length", 512))
        self.batch_size = batch_size
        self._embedder = embedder

    @classmethod
    def load(cls, path: Path | str, batch_size: int = 16) -> Detector | None:
        import joblib

        p = Path(path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.is_file():
            log.warning("ML-детектор не обучен (нет %s) — сигнал ML пропущен", p)
            return None
        return cls(joblib.load(p), batch_size=batch_size)

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from ndv.embeddings import CodeEmbedder

            self._embedder = CodeEmbedder(self.embedding_model, self.max_length, self.batch_size)
        return self._embedder

    def predict(self, funcs: list[FunctionInfo]) -> dict[str, float]:
        if not funcs:
            return {}
        codes = [normalize_for_model(f.code, f.name) for f in funcs]
        X = np.asarray(self.embedder.encode(codes), dtype=np.float32)
        p = self.classifier.predict_proba(X)[:, 1]
        return {f.id: float(v) for f, v in zip(funcs, p)}
