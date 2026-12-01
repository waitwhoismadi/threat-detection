from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ndv.config import load_config
from ndv.pipeline import run_pipeline
from ndv.report import write_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Обнаружение недекларированных возможностей в коде на C")
    p.add_argument("--src", required=True, type=Path, help="каталог с исходным кодом на C")
    p.add_argument("--docs", type=Path, default=None, help="документация (Markdown)")
    p.add_argument("--out", type=Path, default=Path("reports/report.html"), help="путь к HTML-отчёту")
    p.add_argument("--config", type=Path, default=None, help="config.yaml (по умолчанию — из корня проекта)")
    p.add_argument("--no-rules", action="store_true", help="отключить сигнал правил (абляция)")
    p.add_argument("--no-doc", action="store_true", help="отключить сверку с документацией (абляция)")
    p.add_argument("--no-ml", action="store_true", help="отключить ML-детектор (абляция)")
    p.add_argument("--top", type=int, default=10, help="сколько функций вывести в консоль")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    setup_console()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.src.is_dir():
        print(f"Каталог не найден: {args.src}", file=sys.stderr)
        return 2
    if args.docs is not None and not args.docs.is_file():
        print(f"Файл документации не найден: {args.docs}", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    analysis = run_pipeline(
        args.src, args.docs, cfg,
        use_rules=not args.no_rules, use_doc=not args.no_doc, use_ml=not args.no_ml,
    )
    html_path, json_path = write_report(analysis, cfg, args.out)

    print(f"\nТоп-{args.top} функций по риску:")
    print(f"{'#':>3}  {'риск':>5}  {'rules':>5}  {'undoc':>5}  {'ml':>5}  функция")
    fmt = lambda v: "    —" if v is None else f"{v:5.2f}"  # noqa: E731
    for i, r in enumerate(analysis.results[: args.top], 1):
        print(f"{i:>3}  {r.risk:5.2f}  {fmt(r.rule_score)}  {fmt(r.undoc_score)}  {fmt(r.p_ml)}  "
              f"{r.func.file}::{r.func.name}")
    print(f"\nОтчёт: {html_path}\nДанные: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
