#!/usr/bin/env python
"""CppContextMapper: generate a compact map of C/C++ sources using Tree-sitter."""
from __future__ import annotations

import argparse
import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Dict, Any
import warnings

from tree_sitter import Node, Parser
from tree_sitter_languages import get_language

# Suppress known deprecation warnings from tree_sitter when loading languages
warnings.filterwarnings("ignore", category=FutureWarning, module="tree_sitter")


# Extensions considered as C/C++ sources
ALLOWED_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".ixx",
}

# Default ignore list for directories
DEFAULT_IGNORES = {
    ".git",
    ".vscode",
    "include",  # user-requested default ignore
    "build",
    "cmake-build-debug",
    "cmake-build-release",
    "bin",
    "obj",
    "out",
    "dist",
    ".vs",
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "root": None,
    "output": "info.txt",
    "ignore": ["include"],
}

DEFAULT_CONFIG_PATH = Path.home() / ".cpp_context_mapper.json"


@dataclass
class SymbolEntry:
    kind: str
    display: str
    start_line: int
    end_line: int
    depth: int


@dataclass
class ParseContext:
    namespaces: List[str]
    classes: List[str]

    def depth(self) -> int:
        return len(self.namespaces) + len(self.classes)

    def qualified(self, name: str, include_classes: bool = True) -> str:
        parts: List[str] = []
        if self.namespaces:
            parts.extend(self.namespaces)
        if include_classes and self.classes:
            parts.extend(self.classes)
        parts.append(name)
        return "::".join(parts)


def collapse_ws(text: str) -> str:
    return " ".join(text.strip().split())


def should_skip_dir(dirname: str, ignore_dirs: Sequence[str]) -> bool:
    lower = dirname.lower()
    return dirname.startswith(".") or lower in ignore_dirs


def collect_files(root: Path, ignore_dirs: Sequence[str]) -> List[Path]:
    results: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d, ignore_dirs)]
        for filename in filenames:
            ext = Path(filename).suffix.lower()
            if ext in ALLOWED_EXTENSIONS:
                full_path = Path(dirpath, filename)
                results.append(full_path)
    return sorted(results)


def load_parser() -> Parser:
    parser = Parser()
    parser.set_language(get_language("cpp"))
    return parser


def node_text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def find_function_declarator(node: Node) -> Optional[Node]:
    if node.type == "function_declarator":
        return node
    for child in node.children:
        found = find_function_declarator(child)
        if found:
            return found
    return None


def find_identifier_in_declarator(node: Node, source: bytes) -> Optional[str]:
    targets = {"field_identifier", "identifier", "operator_cast", "operator_name"}
    stack = [node]
    best: Optional[Node] = None
    while stack:
        current = stack.pop()
        if current.type in targets:
            best = current
            break
        stack.extend(reversed(current.children))
    if best:
        return collapse_ws(node_text(best, source))
    return None


def extract_signature(node: Node, source: bytes) -> str:
    body = node.child_by_field_name("body")
    end_byte = body.start_byte if body else node.end_byte
    return collapse_ws(source[node.start_byte:end_byte].decode("utf-8", errors="replace"))


def extract_class_bases(node: Node, source: bytes) -> List[str]:
    body = node.child_by_field_name("body")
    if not body:
        return []
    pre_body = source[node.start_byte : body.start_byte].decode("utf-8", errors="replace")
    if ":" not in pre_body:
        return []
    clause = pre_body.split(":", 1)[1]
    bases = [collapse_ws(part) for part in clause.split(",")]
    return [b for b in bases if b]


def add_entry(entries: List[SymbolEntry], kind: str, display: str, node: Node, depth: int) -> None:
    start_line = node.start_point[0] + 1
    end_line = node.end_point[0] + 1
    entries.append(SymbolEntry(kind=kind, display=display, start_line=start_line, end_line=end_line, depth=depth))


def try_add_function_like(node: Node, source: bytes, ctx: ParseContext, entries: List[SymbolEntry]) -> bool:
    func_decl = None
    declarator = node.child_by_field_name("declarator")
    if declarator:
        func_decl = find_function_declarator(declarator)
    if not func_decl:
        func_decl = find_function_declarator(node)
    if not func_decl:
        return False
    name = find_identifier_in_declarator(func_decl, source)
    if not name:
        return False
    qualified_name = ctx.qualified(name)
    signature = extract_signature(node, source)
    display_signature = signature
    if name in signature and (ctx.namespaces or ctx.classes):
        display_signature = signature.replace(name, qualified_name, 1)
    elif ctx.namespaces or ctx.classes:
        display_signature = f"{qualified_name} {signature}"
    depth = ctx.depth() + 1
    kind = "method" if ctx.classes else "function"
    add_entry(entries, kind, display_signature, node, depth)
    return True


def walk(node: Node, source: bytes, ctx: ParseContext, entries: List[SymbolEntry]) -> None:
    if node.type == "namespace_definition":
        name_node = node.child_by_field_name("name")
        ns_name = collapse_ws(node_text(name_node, source)) if name_node else "<anonymous>"
        qualified = ctx.qualified(ns_name, include_classes=False)
        add_entry(entries, "namespace", qualified, node, ctx.depth() + 1)
        body = node.child_by_field_name("body")
        if body:
            ctx.namespaces.append(ns_name)
            for child in body.named_children:
                walk(child, source, ctx, entries)
            ctx.namespaces.pop()
        return

    if node.type in {"class_specifier", "struct_specifier"}:
        name_node = node.child_by_field_name("name")
        cls_name = collapse_ws(node_text(name_node, source)) if name_node else "<anonymous>"
        bases = extract_class_bases(node, source)
        display_name = ctx.qualified(cls_name, include_classes=False)
        if bases:
            display_name = f"{display_name} : {', '.join(bases)}"
        add_entry(entries, "class" if node.type == "class_specifier" else "struct", display_name, node, ctx.depth() + 1)
        body = node.child_by_field_name("body")
        if body:
            ctx.classes.append(cls_name)
            for child in body.named_children:
                walk(child, source, ctx, entries)
            ctx.classes.pop()
        return

    if node.type in {"function_definition", "declaration", "field_declaration"}:
        if try_add_function_like(node, source, ctx, entries):
            return

    # Walk deeper for other constructs
    for child in node.named_children:
        walk(child, source, ctx, entries)


def format_file_block(path: Path, entries: Iterable[SymbolEntry]) -> str:
    lines = [f"{path.as_posix()}:"]
    for entry in entries:
        indent = "  " * max(1, entry.depth)
        lines.append(f"{indent}{entry.kind} {entry.display} [{entry.start_line}-{entry.end_line}]")
    return "\n".join(lines)


def parse_file(path: Path, parser: Parser) -> List[SymbolEntry]:
    source = path.read_bytes()
    tree = parser.parse(source)
    entries: List[SymbolEntry] = []
    ctx = ParseContext(namespaces=[], classes=[])
    walk(tree.root_node, source, ctx, entries)
    return entries


def write_report(root: Path, files: List[Path], parser: Parser, output_path: Path) -> None:
    blocks: List[str] = []
    for file_path in files:
        entries = parse_file(file_path, parser)
        if not entries:
            continue
        rel_path = file_path.relative_to(root)
        blocks.append(format_file_block(rel_path, entries))
    header = "Project map below. Numbers in brackets are line ranges.\n"
    output = header + "\n\n".join(blocks) + ("\n" if blocks else "")
    output_path.write_text(output, encoding="utf-8")


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return DEFAULT_CONFIG.copy()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config is not a JSON object")
    except Exception as exc:
        raise SystemExit(f"Failed to read config {path}: {exc}")
    merged = DEFAULT_CONFIG.copy()
    merged.update(data)
    return merged


def save_config(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def interactive_configure(config_path: Path, config: Dict[str, Any]) -> None:
    print(f"Config path: {config_path}")
    print("Press Enter to keep current value.")
    current_root = config.get("root") or ""
    current_output = config.get("output") or "info.txt"
    current_ignore = config.get("ignore") or []

    root_in = input(f"Project root [{current_root or '<not set>'}]: ").strip()
    output_in = input(f"Output file [{current_output}]: ").strip()
    ignore_in = input(f"Ignore directories (comma-separated) [{', '.join(current_ignore)}]: ").strip()

    new_config = dict(config)
    if root_in:
        new_config["root"] = str(Path(root_in).resolve())
    if output_in:
        new_config["output"] = output_in
    if ignore_in:
        new_config["ignore"] = [item.strip() for item in ignore_in.split(",") if item.strip()]

    save_config(config_path, new_config)
    print(f"Configuration saved to {config_path}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a compact structural map of a C/C++ codebase.")
    parser.add_argument("root", nargs="?", type=Path, help="Root directory of the project to scan. If omitted, uses config.")
    parser.add_argument("-o", "--output", type=Path, help="Output file path (overrides config/default).")
    parser.add_argument(
        "-i",
        "--ignore",
        action="append",
        default=[],
        help="Directory names to ignore (can be used multiple times).",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to config file (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "-cfg",
        "--configure",
        action="store_true",
        help="Open interactive config editor, save, and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    config_path: Path = args.config
    config = load_config(config_path)

    if args.configure:
        interactive_configure(config_path, config)
        return

    root = args.root or (Path(config["root"]) if config.get("root") else None)
    if not root:
        raise SystemExit("Root path is required. Set it via config (-cfg) or pass as an argument.")
    root = root.resolve()
    if not root.exists():
        raise SystemExit(f"Root path not found: {root}")

    output_path = args.output or Path(config.get("output") or "info.txt")
    ignore_dirs = {name.lower() for name in DEFAULT_IGNORES}
    ignore_dirs.update(name.lower() for name in config.get("ignore", []))
    ignore_dirs.update(name.lower() for name in args.ignore)

    files = collect_files(root, ignore_dirs)
    parser = load_parser()
    write_report(root, files, parser, output_path)
    print(f"Done. Scanned {len(files)} files. Result in {output_path}")


if __name__ == "__main__":
    main()
