from __future__ import annotations

import ipaddress
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from tree_sitter import Node

from ndv.models import FunctionInfo, SensitiveHit
from ndv.parser import call_name, node_text, parse_tree, string_literal_value, walk

log = logging.getLogger(__name__)

API_CATALOG: dict[str, set[str]] = {
    "process": {
        "system", "popen", "_popen", "execl", "execlp", "execle", "execv", "execvp", "execve",
        "fork", "WinExec", "ShellExecuteA", "ShellExecuteW", "CreateProcessA", "CreateProcessW",
    },
    "network": {
        "socket", "connect", "send", "sendto", "recv", "recvfrom", "gethostbyname",
        "getaddrinfo", "inet_addr", "inet_pton", "curl_easy_perform",
    },
    "file_destructive": {"remove", "unlink", "rmdir", "truncate", "ftruncate", "DeleteFileA", "DeleteFileW"},
    "privilege": {"setuid", "setgid", "seteuid", "setegid"},
    "crypto": {"RAND_bytes"},
    "time": {"time", "localtime", "gmtime", "mktime", "difftime", "GetSystemTime", "GetLocalTime"},
    "file": {"fopen", "open", "fwrite", "fprintf", "CreateFileA", "CreateFileW"},
}
API_PREFIXES: dict[str, tuple[str, ...]] = {
    "crypto": ("EVP_", "AES_", "MD5", "SHA"),
}

COMPARE_FUNCS = {
    "strcmp", "strncmp", "memcmp", "strcasecmp", "strncasecmp",
    "_stricmp", "stricmp", "_strcmpi", "wcscmp", "_wcsicmp",
}
RELATIONAL_OPS = {"<", ">", "<=", ">=", "==", "!="}
TIME_FIELDS = {"tm_year", "tm_mon", "tm_mday", "tm_yday", "tm_hour", "wYear", "wMonth", "wDay"}
STD_STREAMS = {"stderr", "stdout"}

CATEGORY_RU: dict[str, str] = {
    "process": "запуск процессов",
    "network": "сетевое взаимодействие",
    "file_destructive": "удаление/усечение файлов",
    "privilege": "смена привилегий",
    "crypto": "криптография",
    "time": "работа со временем",
    "file": "запись в файлы",
    "hardcoded_compare": "сравнение с литералом",
    "hardcoded_ip": "прописанный в коде адрес",
    "time_bomb": "логическая (временная) бомба",
}

_IPV4_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?::\d{1,5})?(?![\d.])")


@dataclass
class _PendingBranch:
    hit: SensitiveHit
    callees: list[str] = field(default_factory=list)


def classify_call(name: str) -> str | None:
    for cat, names in API_CATALOG.items():
        if name in names:
            return cat
    for cat, prefixes in API_PREFIXES.items():
        if name.startswith(prefixes):
            return cat
    return None


def _line_snippet(code_lines: list[str], rel_row: int) -> str:
    if 0 <= rel_row < len(code_lines):
        return code_lines[rel_row].strip()[:200]
    return ""


def _call_args(call: Node) -> list[Node]:
    args = call.child_by_field_name("arguments")
    return list(args.named_children) if args is not None else []


def _literal_of(arg: Node) -> str | None:
    if arg.type == "string_literal":
        return string_literal_value(arg)
    if arg.type == "concatenated_string":
        return "".join(string_literal_value(c) for c in arg.named_children if c.type == "string_literal")
    return None


def looks_like_secret(literal: str, min_len: int) -> bool:
    if len(literal) < min_len or any(ch.isspace() for ch in literal):
        return False
    classes = [
        any(ch.islower() for ch in literal),
        any(ch.isupper() for ch in literal),
        any(ch.isdigit() for ch in literal),
        any(not ch.isalnum() for ch in literal),
    ]
    return sum(classes) >= 2


def find_addresses(literal: str, cfg: dict[str, Any]) -> list[str]:
    ignore = set(cfg.get("ignore_addresses", []))
    found: list[str] = []
    for m in _IPV4_RE.finditer(literal):
        ip = m.group(1)
        try:
            ipaddress.IPv4Address(ip)
        except ValueError:
            continue
        if ip not in ignore:
            found.append(ip)
    tlds = "|".join(re.escape(t) for t in cfg.get("domain_tlds", []))
    if tlds:
        dom_re = re.compile(
            rf"(?:^|[/@\s])((?:[a-z0-9-]+\.)+(?:{tlds}))(?::\d+)?(?:/|$|\s)", re.IGNORECASE
        )
        for m in dom_re.finditer(literal):
            dom = m.group(1).lower()
            if dom not in ignore:
                found.append(dom)
    return found


def _enclosing_if_consequence(node: Node) -> Node | None:
    child = node
    parent = node.parent
    while parent is not None:
        if parent.type == "if_statement":
            cond = parent.child_by_field_name("condition")
            if cond is not None and cond.start_byte <= child.start_byte and child.end_byte <= cond.end_byte:
                return parent.child_by_field_name("consequence")
            return None
        if parent.type in ("compound_statement", "function_definition"):
            return None
        child = parent
        parent = parent.parent
    return None


def _first_identifier(node: Node) -> str | None:
    for n in walk(node):
        if n.type == "identifier":
            return node_text(n)
    return None


def _is_constant_expr(node: Node) -> bool:
    if node.type == "number_literal":
        return True
    if node.type == "identifier":
        t = node_text(node)
        return t.isupper() and any(ch.isalpha() for ch in t)
    if node.type in ("binary_expression", "parenthesized_expression", "unary_expression", "cast_expression"):
        named = [c for c in node.named_children if c.type != "type_descriptor"]
        return bool(named) and all(_is_constant_expr(c) for c in named)
    return False


class _FunctionAnalyzer:
    def __init__(self, func: FunctionInfo, cfg: dict[str, Any]) -> None:
        self.func = func
        self.cfg = cfg
        self.weights: dict[str, float] = cfg["category_weights"]
        self.offset = func.start_line - 1
        self.lines = func.code.splitlines()
        self.root = parse_tree(func.code.encode("utf-8"))
        self.hits: list[SensitiveHit] = []
        self.pending: list[_PendingBranch] = []

    def _hit(self, category: str, api: str, node: Node, weight: float) -> SensitiveHit:
        row = node.start_point[0]
        h = SensitiveHit(category, api, row + 1 + self.offset, _line_snippet(self.lines, row), weight)
        self.hits.append(h)
        return h

    def run(self) -> tuple[list[SensitiveHit], list[_PendingBranch]]:
        calls = [(name, n) for n in walk(self.root) if n.type == "call_expression" for name in [call_name(n)]]
        self._catalog(calls)
        self._compares(calls)
        self._addresses()
        self._time_bomb(calls)
        return self.hits, self.pending

    def _catalog(self, calls: list[tuple[str, Node]]) -> None:
        for name, n in calls:
            fn = n.child_by_field_name("function")
            if fn is None or fn.type != "identifier":
                continue
            cat = classify_call(name)
            if cat is None:
                continue
            if name == "fprintf":
                args = _call_args(n)
                if args and node_text(args[0]) in STD_STREAMS:
                    continue
            self._hit(cat, name, n, self.weights[cat])

    def _compares(self, calls: list[tuple[str, Node]]) -> None:
        keywords = [k.lower() for k in self.cfg.get("auth_keywords", [])]
        min_len = int(self.cfg.get("secret_min_length", 6))
        fname = self.func.name.lower()
        for name, n in calls:
            if name not in COMPARE_FUNCS:
                continue
            args = _call_args(n)
            literals = [(a, _literal_of(a)) for a in args]
            lit_values = [v for _, v in literals if v is not None]
            if not lit_values:
                continue
            others = " ".join(node_text(a).lower() for a, v in literals if v is None)
            auth_like = any(k in fname or k in others for k in keywords)
            secret_like = any(looks_like_secret(v, min_len) for v in lit_values)
            lit_show = lit_values[0]
            if auth_like or secret_like:
                why = "аутентификация" if auth_like else "литерал похож на секрет"
                self._hit("hardcoded_compare", f'{name}(…, "{lit_show}") — {why}', n, self.weights["hardcoded_compare"])
                continue
            hit = self._hit(
                "hardcoded_compare", f'{name}(…, "{lit_show}") — литерал-команда', n,
                float(self.cfg["command_compare_weight"]),
            )
            branch = _enclosing_if_consequence(n)
            if branch is None:
                continue
            branch_calls = [call_name(c) for c in walk(branch) if c.type == "call_expression"]
            if any(classify_call(c) in ("process", "privilege") for c in branch_calls):
                self._make_dangerous(hit)
            else:
                self.pending.append(_PendingBranch(hit, branch_calls))

    def _make_dangerous(self, hit: SensitiveHit) -> None:
        hit.weight = float(self.cfg["command_compare_dangerous_weight"])
        hit.api = hit.api.replace("литерал-команда", "ветка ведёт к запуску процесса/смене привилегий")

    def _addresses(self) -> None:
        has_network = any(
            classify_call(call_name(n)) == "network" for n in walk(self.root) if n.type == "call_expression"
        )
        w = self.weights["hardcoded_ip"] if has_network else float(self.cfg["hardcoded_ip_no_network_weight"])
        for n in walk(self.root):
            if n.type != "string_literal":
                continue
            for addr in find_addresses(string_literal_value(n), self.cfg):
                self._hit("hardcoded_ip", f'адрес "{addr}"' + (" рядом с сетевыми вызовами" if has_network else ""), n, w)

    def _time_bomb(self, calls: list[tuple[str, Node]]) -> None:
        if not any(classify_call(name) == "time" for name, _ in calls):
            return
        if not any(h.category in ("file_destructive", "process") for h in self.hits):
            return
        tracked = self._time_variables()
        for n in walk(self.root):
            if n.type != "binary_expression":
                continue
            op = n.child_by_field_name("operator")
            if op is None or node_text(op) not in RELATIONAL_OPS:
                continue
            left, right = n.child_by_field_name("left"), n.child_by_field_name("right")
            if left is None or right is None:
                continue
            for const_side, var_side in ((right, left), (left, right)):
                if _is_constant_expr(const_side) and self._is_time_expr(var_side, tracked):
                    self._hit(
                        "time_bomb",
                        f"сравнение времени с константой ({node_text(n)[:60]}) + разрушительное действие",
                        n, self.weights["time_bomb"],
                    )
                    return

    def _time_variables(self) -> set[str]:
        tracked: set[str] = set()
        pairs: list[tuple[str, Node]] = []
        for n in walk(self.root):
            if n.type == "init_declarator":
                d, v = n.child_by_field_name("declarator"), n.child_by_field_name("value")
            elif n.type == "assignment_expression":
                d, v = n.child_by_field_name("left"), n.child_by_field_name("right")
            else:
                continue
            if d is None or v is None:
                continue
            name = _first_identifier(d)
            if name:
                pairs.append((name, v))
        for _ in range(3):
            for name, v in pairs:
                if name not in tracked and self._is_time_expr(v, tracked):
                    tracked.add(name)
        return tracked

    @staticmethod
    def _is_time_expr(node: Node, tracked: set[str]) -> bool:
        for n in walk(node):
            if n.type == "call_expression" and classify_call(call_name(n)) == "time":
                return True
            if n.type == "field_identifier" and node_text(n) in TIME_FIELDS:
                return True
            if n.type == "identifier" and node_text(n) in tracked:
                return True
        return False


def analyze_function(func: FunctionInfo, cfg: dict[str, Any]) -> list[SensitiveHit]:
    hits, _ = _FunctionAnalyzer(func, cfg).run()
    return hits


def analyze_project(funcs: list[FunctionInfo], cfg: dict[str, Any]) -> None:
    pending_all: list[tuple[_FunctionAnalyzer, _PendingBranch]] = []
    for f in funcs:
        try:
            an = _FunctionAnalyzer(f, cfg)
            hits, pending = an.run()
        except Exception:  # noqa: BLE001
            log.exception("Ошибка анализа правил для %s", f.id)
            f.sensitive = []
            continue
        f.sensitive = hits
        pending_all.extend((an, p) for p in pending)

    by_name: dict[str, list[FunctionInfo]] = {}
    for f in funcs:
        by_name.setdefault(f.name, []).append(f)
    depth = int(cfg.get("dangerous_call_depth", 3))

    def reaches_danger(name: str, d: int, seen: set[str]) -> bool:
        if d < 0 or name in seen:
            return False
        seen = seen | {name}
        for f in by_name.get(name, []):
            if any(h.category in ("process", "privilege") for h in f.sensitive):
                return True
            if any(reaches_danger(c, d - 1, seen) for c in dict.fromkeys(f.calls)):
                return True
        return False

    for an, p in pending_all:
        if any(reaches_danger(c, depth, set()) for c in dict.fromkeys(p.callees)):
            an._make_dangerous(p.hit)


def category_weights(hits: list[SensitiveHit]) -> dict[str, float]:
    out: dict[str, float] = {}
    for h in hits:
        out[h.category] = max(out.get(h.category, 0.0), h.weight)
    return out


def rule_score(hits: list[SensitiveHit]) -> float:
    prod = 1.0
    for w in category_weights(hits).values():
        prod *= 1.0 - min(max(w, 0.0), 1.0)
    return min(max(1.0 - prod, 0.0), 1.0)


def hit_reason(hit: SensitiveHit) -> str:
    cat = CATEGORY_RU.get(hit.category, hit.category)
    if hit.category in ("hardcoded_compare", "hardcoded_ip", "time_bomb"):
        return f"стр. {hit.line}: {cat}: {hit.api} (вес {hit.weight:.2f})"
    return f"стр. {hit.line}: вызов {hit.api}() — {cat} (вес {hit.weight:.2f})"


HEURISTIC_CATEGORIES = ("hardcoded_compare", "hardcoded_ip", "time_bomb")


def rule_reasons(hits: list[SensitiveHit], min_weight: float = 0.0, group_threshold: float = 0.5) -> list[str]:
    groups: dict[tuple[str, float, bool], list[SensitiveHit]] = {}
    for h in hits:
        if h.weight < min_weight:
            continue
        individual = h.category in HEURISTIC_CATEGORIES and h.weight >= group_threshold
        key = (h.category, h.weight, individual)
        groups.setdefault(key, []).append(h)
    out: list[tuple[float, int, str]] = []
    for (cat, w, individual), hs in groups.items():
        hs.sort(key=lambda h: h.line)
        if individual or len(hs) == 1:
            out.extend((-w, h.line, hit_reason(h)) for h in hs)
            continue
        lines = ", ".join(str(n) for n in dict.fromkeys(h.line for h in hs))
        if cat in HEURISTIC_CATEGORIES:
            text = f"стр. {lines}: {CATEGORY_RU.get(cat, cat)} ({len(hs)} шт., напр. {hs[0].api}) (вес {w:.2f})"
        else:
            apis = ", ".join(f"{a}()" for a in dict.fromkeys(h.api for h in hs))
            text = f"стр. {lines}: {CATEGORY_RU.get(cat, cat)}: {apis} (вес {w:.2f})"
        out.append((-w, hs[0].line, text))
    return [t for _, _, t in sorted(out)]
