from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ndv.anonymize import anonymize_juliet, leaked_label_tokens  # noqa: E402
from ndv.parser import parse_file  # noqa: E402

log = logging.getLogger("prepare_juliet")

TARGET_CWES = (
    "CWE506_Embedded_Malicious_Code",
    "CWE510_Trapdoor",
    "CWE511_Logic_Time_Bomb",
    "CWE259_Hard_Coded_Password",
    "CWE321_Hard_Coded_Cryptographic_Key",
)
SKIP_NAMES = {"main", "printLine", "printWLine", "printIntLine", "printLongLine", "printHexCharLine",
              "printUnsignedLine", "printFloatLine", "printDoubleLine", "printStructLine", "printBytesLine",
              "printSizeTLine", "printLongLongLine", "printWcharLine", "decodeHexChars", "decodeHexWChars"}
_GROUP_RE = re.compile(r"(_\d+)[a-z]$")
_WRAPPER_RE = re.compile(r"(^|_)good$")
DEAD_BRANCH_MARKERS = ("Benign, fixed string", "INCIDENTAL: CWE 561 Dead Code")


def label_of(name: str) -> int | None:
    if name in SKIP_NAMES or _WRAPPER_RE.search(name):
        return None
    low = name.lower()
    if "bad" in low:
        return 1
    if "good" in low:
        return 0
    return None


def group_of(path: Path) -> str:
    return _GROUP_RE.sub(r"\1", path.stem)


def cwe_of(path: Path) -> str:
    m = re.match(r"(CWE\d+)", path.name)
    return m.group(1) if m else "?"


def extract(path: Path, root: Path, labels: set[int], drop_dead_branch_goods: bool = True) -> list[dict[str, Any]]:
    out = []
    for f in parse_file(path, root):
        lab = label_of(f.name)
        if lab is None or lab not in labels:
            continue
        if drop_dead_branch_goods and lab == 0 and any(m in f.code for m in DEAD_BRANCH_MARKERS):
            continue
        code = anonymize_juliet(f.code, f.name)
        out.append({
            "code": code, "label": lab, "cwe": cwe_of(path), "group": group_of(path),
            "source_file": path.relative_to(root).as_posix(), "orig_name": f.name, "orig_code": f.code,
        })
    return out


def dedupe(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_hash[hashlib.sha1(r["code"].encode("utf-8")).hexdigest()].append(r)
    kept: list[dict[str, Any]] = []
    stats = {"conflicting_removed": 0, "duplicates_removed": 0}
    for rs in by_hash.values():
        if len({r["label"] for r in rs}) > 1:
            stats["conflicting_removed"] += len(rs)
            continue
        kept.append(rs[0])
        stats["duplicates_removed"] += len(rs) - 1
    return kept, stats


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Juliet → датасет функций для ML-детектора")
    ap.add_argument("--juliet", required=True, type=Path, help="путь к папке testcases")
    ap.add_argument("--out", type=Path, default=Path("data/juliet_functions.jsonl"))
    ap.add_argument("--extra-negatives", type=int, default=None,
                    help="число good-функций из других CWE (по умолчанию — столько же, сколько позитивов)")
    ap.add_argument("--max-extra-per-file", type=int, default=2)
    ap.add_argument("--keep-dead-branch-goods", action="store_true",
                    help="не исключать good-функции с мёртвой веткой-заглушкой (для сравнения, есть утечка)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show-examples", type=int, default=2, help="показать N примеров до/после анонимизации")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    root: Path = args.juliet
    if not root.is_dir():
        print(f"Нет каталога {root}", file=sys.stderr)
        return 2

    core: list[dict[str, Any]] = []
    for cwe_dir in TARGET_CWES:
        d = root / cwe_dir
        if not d.is_dir():
            print(f"[!] нет каталога {cwe_dir} — пропуск")
            continue
        files = sorted(d.rglob("*.c"))
        for p in files:
            core.extend(extract(p, root, {0, 1}, not args.keep_dead_branch_goods))
        print(f"{cwe_dir}: файлов .c {len(files)}")
    core, st_core = dedupe(core)
    n_pos = sum(r["label"] for r in core)

    n_extra = n_pos if args.extra_negatives is None else args.extra_negatives
    rng = random.Random(args.seed)
    other = sorted(p for d in root.iterdir() if d.is_dir() and d.name not in TARGET_CWES for p in d.rglob("*.c"))
    rng.shuffle(other)
    core_hashes = {hashlib.sha1(r["code"].encode("utf-8")).hexdigest() for r in core}
    extra: list[dict[str, Any]] = []
    seen: set[str] = set(core_hashes)
    for p in other:
        if len(extra) >= n_extra:
            break
        cands = extract(p, root, {0}, not args.keep_dead_branch_goods)
        rng.shuffle(cands)
        for r in cands[: args.max_extra_per_file]:
            h = hashlib.sha1(r["code"].encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            r["extra_negative"] = True
            extra.append(r)
    extra = extra[:n_extra]
    for r in core:
        r["extra_negative"] = False
    records = core + extra

    leaked = [(r["source_file"], t) for r in records for t in leaked_label_tokens(r["code"])]
    if leaked:
        print(f"[!] остались идентификаторы с меткой: {len(leaked)}, примеры: {leaked[:5]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in records:
            row = {k: r[k] for k in ("code", "label", "cwe", "group", "source_file", "extra_negative")}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n=== Статистика ===")
    print(f"удалено конфликтующих (одинаковый код, разные метки): {st_core['conflicting_removed']}")
    print(f"удалено точных дубликатов: {st_core['duplicates_removed']}")
    print(f"всего записей: {len(records)}  позитивов: {n_pos}  негативов: {len(records) - n_pos} "
          f"(из них доп. негативов из других CWE: {len(extra)})")
    print(f"тест-кейсов (групп): {len({r['group'] for r in records})}")
    by_cwe: dict[str, Counter[int]] = defaultdict(Counter)
    for r in records:
        by_cwe["другие CWE" if r["extra_negative"] else r["cwe"]][r["label"]] += 1
    print(f"\n{'CWE':<14}{'bad(1)':>8}{'good(0)':>9}")
    for cwe, c in sorted(by_cwe.items()):
        print(f"{cwe:<14}{c[1]:>8}{c[0]:>9}")
    print(f"доп. негативы — из {len({r['cwe'] for r in extra})} разных CWE")

    if args.show_examples:
        rng2 = random.Random(args.seed + 1)
        picks = []
        for lab in (1, 0):
            pool = [r for r in core if r["label"] == lab and len(r["orig_code"]) < 1500]
            if pool:
                picks.append(rng2.choice(pool))
        for r in picks[: args.show_examples]:
            print(f"\n--- {r['source_file']} :: {r['orig_name']} (метка {r['label']}) — ДО ---")
            print(r["orig_code"])
            print("--- ПОСЛЕ ---")
            print(r["code"])
    print(f"\nСохранено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
