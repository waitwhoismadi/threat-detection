from __future__ import annotations

import logging
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import tree_sitter_c
from tree_sitter import Language, Node, Parser

from ndv.models import FunctionInfo

log = logging.getLogger(__name__)

C_SUFFIXES = (".c", ".h")


@lru_cache(maxsize=1)
def get_parser() -> Parser:
    return Parser(Language(tree_sitter_c.language()))


def parse_tree(source: bytes) -> Node:
    return get_parser().parse(source).root_node


def node_text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def walk(node: Node) -> Iterator[Node]:
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        stack.extend(reversed(cur.children))


def function_name(func_node: Node) -> str | None:
    decl = func_node.child_by_field_name("declarator")
    while decl is not None and decl.type != "function_declarator":
        decl = decl.child_by_field_name("declarator")
    if decl is None:
        return None
    name_node = decl.child_by_field_name("declarator")
    while name_node is not None and name_node.type not in ("identifier", "field_identifier"):
        inner = name_node.child_by_field_name("declarator")
        if inner is None:
            named = [c for c in name_node.named_children]
            inner = named[0] if named else None
        name_node = inner
    return node_text(name_node) if name_node is not None else None


def call_name(call_node: Node) -> str:
    fn = call_node.child_by_field_name("function")
    if fn is None:
        return ""
    if fn.type == "identifier":
        return node_text(fn)
    if fn.type == "field_expression":
        field_node = fn.child_by_field_name("field")
        return node_text(field_node) if field_node is not None else node_text(fn)
    return node_text(fn)


def string_literal_value(node: Node) -> str:
    raw = node_text(node)
    first = raw.find('"')
    last = raw.rfind('"')
    if first == -1 or last <= first:
        return raw
    return raw[first + 1 : last]


def iter_calls(root: Node) -> Iterator[tuple[str, Node]]:
    for n in walk(root):
        if n.type == "call_expression":
            yield call_name(n), n


def _function_from_node(node: Node, source: bytes, rel_path: str) -> FunctionInfo | None:
    name = function_name(node)
    if not name:
        return None
    code = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
    calls: list[str] = []
    strings: list[str] = []
    numbers: list[str] = []
    for n in walk(node):
        if n.type == "call_expression":
            calls.append(call_name(n))
        elif n.type == "string_literal":
            strings.append(string_literal_value(n))
        elif n.type == "number_literal":
            numbers.append(node_text(n))
    return FunctionInfo(
        id=f"{rel_path}::{name}",
        name=name,
        file=rel_path,
        start_line=node.start_point[0] + 1,
        end_line=node.end_point[0] + 1,
        code=code,
        calls=calls,
        string_literals=strings,
        numeric_literals=numbers,
    )


def parse_source(source: bytes | str, rel_path: str = "<memory>") -> list[FunctionInfo]:
    if isinstance(source, str):
        source = source.encode("utf-8")
    root = parse_tree(source)
    if root.has_error:
        log.warning("Ошибки разбора в %s — результат может быть неполным", rel_path)
    funcs: list[FunctionInfo] = []
    for n in walk(root):
        if n.type == "function_definition":
            try:
                fi = _function_from_node(n, source, rel_path)
            except Exception:  # noqa: BLE001
                log.exception("Не удалось разобрать функцию в %s:%d", rel_path, n.start_point[0] + 1)
                continue
            if fi is not None:
                funcs.append(fi)
    return funcs


def parse_file(path: Path, root: Path) -> list[FunctionInfo]:
    rel = path.relative_to(root).as_posix()
    try:
        data = path.read_bytes()
    except OSError:
        log.exception("Не удалось прочитать %s", path)
        return []
    try:
        return parse_source(data, rel)
    except Exception:  # noqa: BLE001
        log.exception("Не удалось разобрать %s", path)
        return []


def build_call_graph(funcs: list[FunctionInfo]) -> None:
    by_name: dict[str, list[FunctionInfo]] = {}
    for f in funcs:
        by_name.setdefault(f.name, []).append(f)
    for f in funcs:
        f.callers = []
    for caller in funcs:
        for callee_name in dict.fromkeys(caller.calls):
            targets = by_name.get(callee_name, [])
            same_file = [t for t in targets if t.file == caller.file]
            for t in same_file or targets:
                if t is not caller and caller.id not in t.callers:
                    t.callers.append(caller.id)


def parse_project(src: Path) -> list[FunctionInfo]:
    src = Path(src)
    funcs: list[FunctionInfo] = []
    for path in sorted(p for p in src.rglob("*") if p.suffix.lower() in C_SUFFIXES and p.is_file()):
        funcs.extend(parse_file(path, src))
    build_call_graph(funcs)
    log.info("Найдено функций: %d", len(funcs))
    return funcs


def strip_comments(code: str) -> str:
    data = code.encode("utf-8")
    root = parse_tree(data)
    spans = [(n.start_byte, n.end_byte) for n in walk(root) if n.type == "comment"]
    if not spans:
        return code
    out = bytearray()
    pos = 0
    for start, end in sorted(spans):
        out += data[pos:start]
        out += b" "
        pos = end
    out += data[pos:]
    return out.decode("utf-8", errors="replace")
