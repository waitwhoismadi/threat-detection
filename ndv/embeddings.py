from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

log = logging.getLogger(__name__)


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class CodeEmbedder:
    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 16, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or pick_device()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        except OSError:
            log.info("Модель %s не найдена в кеше — загрузка (один раз)", model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self._torch = torch

    def encode(self, codes: Sequence[str], show_progress: bool = False) -> np.ndarray:
        torch = self._torch
        out: list[np.ndarray] = []
        batches = range(0, len(codes), self.batch_size)
        if show_progress:
            from tqdm import tqdm

            batches = tqdm(batches, desc=f"эмбеддинги {self.model_name}", unit="batch")
        with torch.inference_mode():
            for i in batches:
                batch = list(codes[i : i + self.batch_size])
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length,
                                     return_tensors="pt").to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
                out.append(pooled.cpu().numpy())
        if not out:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)
