from __future__ import annotations

import re

from tree_sitter import Node

from ndv.parser import parse_tree, strip_comments, walk

LABEL_RE = re.compile(r"bad|good|sink|source", re.IGNORECASE)
CWE_RE = re.compile(r"^CWE\d+", re.IGNORECASE)
OMIT_RE = re.compile(
    r"^[ \t]*#[ \t]*(?:ifndef|ifdef|if)[^\n]*OMIT(?:BAD|GOOD)[^\n]*$"
    r"|^[ \t]*#[ \t]*endif[ \t]*(?:/\*[^\n]*OMIT(?:BAD|GOOD)[^\n]*\*/)?[ \t]*$",
    re.MULTILINE,
)
_HEAD_SPEC_RE = re.compile(r"^\s*(?:(?:static|inline|__inline|__inline__|extern)\s+)+")
_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)

IDENT_TYPES = ("identifier", "field_identifier", "type_identifier")


def _tidy(code: str) -> str:
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = _HEAD_SPEC_RE.sub("", code)
    code = _TRAILING_WS_RE.sub("", code)
    code = _BLANK_LINES_RE.sub("\n\n", code)
    return code.strip() + "\n"


def _is_call_target(node: object) -> bool:
    parent = node.parent  # type: ignore[attr-defined]
    return parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == node


def _declared_name(decl: Node | None) -> str | None:
    node = decl
    while node is not None:
        if node.type == "identifier":
            return (node.text or b"").decode("utf-8", errors="replace")
        if node.type == "function_declarator":
            return None
        node = node.child_by_field_name("declarator")
    return None


def local_names(root: Node) -> set[str]:
    func_def = next((n for n in walk(root) if n.type == "function_definition"), None)
    if func_def is None:
        return set()
    names: set[str] = set()
    decl = func_def.child_by_field_name("declarator")
    while decl is not None and decl.type != "function_declarator":
        decl = decl.child_by_field_name("declarator")
    params = decl.child_by_field_name("parameters") if decl is not None else None
    for p in params.named_children if params is not None else []:
        if p.type == "parameter_declaration":
            name = _declared_name(p.child_by_field_name("declarator"))
            if name:
                names.add(name)
    body = func_def.child_by_field_name("body")
    for n in walk(body) if body is not None else []:
        if n.type == "declaration":
            for d in n.children_by_field_name("declarator"):
                name = _declared_name(d)
                if name:
                    names.add(name)
    return names


def _rename_identifiers(code: str, own_name: str, anonymize_labels: bool) -> str:
    data = code.encode("utf-8")
    root = parse_tree(data)
    locals_ = local_names(root) - {own_name}
    mapping: dict[str, str] = {own_name: "func"}
    counters = {"helper": 0, "var": 0, "type": 0}
    spans: list[tuple[int, int, str]] = []
    for n in walk(root):
        if n.type not in IDENT_TYPES:
            continue
        text = (n.text or b"").decode("utf-8", errors="replace")
        if text not in mapping:
            if n.type == "identifier" and text in locals_:
                counters["var"] += 1
                mapping[text] = f"var_{counters['var']}"
                spans.append((n.start_byte, n.end_byte, mapping[text]))
                continue
            if not anonymize_labels or not (LABEL_RE.search(text) or CWE_RE.match(text)):
                continue
            if _is_call_target(n):
                kind = "helper"
            elif n.type == "type_identifier":
                kind = "type"
            else:
                kind = "var"
            counters[kind] += 1
            mapping[text] = f"{kind}_{counters[kind]}"
        elif text in locals_ and n.type != "identifier":
            continue
        spans.append((n.start_byte, n.end_byte, mapping[text]))
    out = bytearray()
    pos = 0
    for start, end, new in sorted(spans):
        out += data[pos:start] + new.encode("utf-8")
        pos = end
    out += data[pos:]
    return out.decode("utf-8", errors="replace")


def anonymize_juliet(code: str, own_name: str) -> str:
    code = strip_comments(code)
    code = OMIT_RE.sub("", code)
    code = _rename_identifiers(code, own_name, anonymize_labels=True)
    return _tidy(code)


def normalize_for_model(code: str, own_name: str) -> str:
    code = strip_comments(code)
    code = _rename_identifiers(code, own_name, anonymize_labels=False)
    return _tidy(code)


def leaked_label_tokens(code: str) -> list[str]:
    root = parse_tree(code.encode("utf-8"))
    out = []
    for n in walk(root):
        if n.type in IDENT_TYPES:
            t = (n.text or b"").decode("utf-8", errors="replace")
            if LABEL_RE.search(t) or CWE_RE.match(t):
                out.append(t)
    return out
