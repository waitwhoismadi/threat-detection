from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ndv.config import PROJECT_ROOT, load_config  # noqa: E402

log = logging.getLogger("train_detector")

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
_TOKEN_RE = r"[A-Za-z_][A-Za-z0-9_]*|\d+|\"[^\"\n]*\"|[^\sA-Za-z0-9_]"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def embed_cached(codes: list[str], model_name: str, max_length: int, batch_size: int, cache_dir: Path) -> np.ndarray:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", model_name)
    npy, sig_path = cache_dir / f"emb_{safe}.npy", cache_dir / f"emb_{safe}.sha1"
    sig = hashlib.sha1((f"{max_length}\n" + "\x00".join(codes)).encode("utf-8")).hexdigest()
    if npy.is_file() and sig_path.is_file() and sig_path.read_text().strip() == sig:
        print(f"эмбеддинги из кеша: {npy}")
        return np.load(npy)
    from ndv.embeddings import CodeEmbedder

    emb = CodeEmbedder(model_name, max_length=max_length, batch_size=batch_size)
    print(f"считаю эмбеддинги на {emb.device} ...")
    X = emb.encode(codes, show_progress=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy, X)
    sig_path.write_text(sig)
    return X


def metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    pred = (p >= thr).astype(int)
    out: dict[str, Any] = {
        "n": int(len(y)), "positives": int(y.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None
    if out["positives"] == 0:
        out["false_positive_rate"] = float(pred.mean()) if len(pred) else None
    return out


def fit_lr(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> GridSearchCV:
    gs = GridSearchCV(
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
        {"C": C_GRID}, scoring="f1", cv=GroupKFold(n_splits=5), n_jobs=1,
    )
    gs.fit(X, y, groups=groups)
    return gs


def leak_check(codes: list[str], y: np.ndarray, groups: np.ndarray, tr: np.ndarray, te: np.ndarray, top: int) -> dict[str, Any]:
    vec = CountVectorizer(token_pattern=_TOKEN_RE, lowercase=False, binary=True, min_df=3)
    Xtr = vec.fit_transform([codes[i] for i in tr])
    Xte = vec.transform([codes[i] for i in te])
    gs = GridSearchCV(LogisticRegression(class_weight="balanced", max_iter=5000), {"C": [0.1, 1.0, 10.0]},
                      scoring="f1", cv=GroupKFold(n_splits=5))
    gs.fit(Xtr, y[tr], groups=groups[tr])
    p = gs.predict_proba(Xte)[:, 1]
    coef = gs.best_estimator_.coef_[0]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(coef)
    return {
        "test": metrics(y[te], p),
        "top_bad_tokens": [(str(names[i]), round(float(coef[i]), 2)) for i in order[::-1][:top]],
        "top_good_tokens": [(str(names[i]), round(float(coef[i]), 2)) for i in order[:top]],
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config()["detector"]
    ap = argparse.ArgumentParser(description="Обучение ML-детектора на Juliet")
    ap.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "juliet_functions.jsonl")
    ap.add_argument("--model", default=cfg["embedding_model"], help="microsoft/unixcoder-base | microsoft/codebert-base")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / cfg["model_path"])
    ap.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "reports" / "detector_metrics.json")
    ap.add_argument("--max-length", type=int, default=int(cfg["max_length"]))
    ap.add_argument("--batch-size", type=int, default=int(cfg["batch_size"]))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-leak-check", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    for noisy in ("httpx", "httpx2", "huggingface_hub", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    rows = load_jsonl(args.data)
    codes = [r["code"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    cwes = np.array(["other" if r.get("extra_negative") else r["cwe"] for r in rows])
    print(f"записей: {len(rows)}, позитивов: {int(y.sum())}, групп: {len(set(groups.tolist()))}")

    X = embed_cached(codes, args.model, args.max_length, args.batch_size, PROJECT_ROOT / "data")
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed).split(X, y, groups))
    assert not set(groups[tr]) & set(groups[te]), "тест-кейсы пересекаются между train и test"
    print(f"train: {len(tr)} (поз. {int(y[tr].sum())}), test: {len(te)} (поз. {int(y[te].sum())})")

    gs = fit_lr(X[tr], y[tr], groups[tr], args.seed)
    clf = gs.best_estimator_
    p = clf.predict_proba(X[te])[:, 1]
    res: dict[str, Any] = {
        "embedding_model": args.model, "max_length": args.max_length,
        "best_C": float(gs.best_params_["C"]), "cv_f1": float(gs.best_score_),
        "split": {"method": "GroupShuffleSplit по тест-кейсам", "test_size": 0.2, "random_state": args.seed,
                  "train": int(len(tr)), "test": int(len(te))},
        "test": metrics(y[te], p),
        "per_cwe": {c: metrics(y[te][cwes[te] == c], p[cwes[te] == c]) for c in sorted(set(cwes[te].tolist()))},
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    if not args.no_leak_check:
        res["leak_check_bag_of_tokens"] = leak_check(codes, y, groups, tr, te, top=15)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": clf, "embedding_model": args.model, "max_length": args.max_length,
                 "threshold": 0.5, "metrics": res["test"]}, args.out)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    t = res["test"]
    print(f"\nлучший C = {res['best_C']} (CV F1 = {res['cv_f1']:.3f})")
    print(f"TEST: precision {t['precision']:.3f}  recall {t['recall']:.3f}  F1 {t['f1']:.3f}  "
          f"ROC-AUC {t['roc_auc']:.3f}  CM {t['confusion_matrix']}")
    print(f"\n{'CWE':<8}{'n':>5}{'поз':>5}{'P':>7}{'R':>7}{'F1':>7}{'AUC':>7}{'FPR':>7}")
    for c, m in res["per_cwe"].items():
        auc = "—" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
        fpr = "" if m.get("false_positive_rate") is None else f"{m['false_positive_rate']:.3f}"
        print(f"{c:<8}{m['n']:>5}{m['positives']:>5}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{auc:>7}{fpr:>7}")
    if "leak_check_bag_of_tokens" in res:
        lc = res["leak_check_bag_of_tokens"]
        print(f"\nПроверка утечки (мешок токенов): F1 {lc['test']['f1']:.3f}, ROC-AUC {lc['test']['roc_auc']:.3f}")
        print("  токены → bad :", ", ".join(f"{n}({c})" for n, c in lc["top_bad_tokens"]))
        print("  токены → good:", ", ".join(f"{n}({c})" for n, c in lc["top_good_tokens"]))
    if t["f1"] > 0.98:
        print("\n[!] F1 > 0.98 — подозрение на утечку метки, см. информативные токены выше")
    print(f"\nМодель: {args.out}\nМетрики: {args.metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
