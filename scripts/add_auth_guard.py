"""Add the Module 1 sign-in guard to Streamlit pages that do not have it yet (idempotent, with .bak backups).

    python -m scripts.add_auth_guard --dry-run     # show what would change
    python -m scripts.add_auth_guard               # patch dashboard/Home.py and dashboard/pages/*.py

The guard is inserted directly after the page's top-level `st.set_page_config(...)` call:

    from dashboard.components.auth_ui import require_login  # noqa: E402
    require_login()

Pages without a set_page_config call are NOT changed; they are listed so you can add the two lines by hand.
"""
import argparse
import ast
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "require_login("
GUARD = ["from dashboard.components.auth_ui import require_login  # noqa: E402", "require_login()"]


def insertion_line(source: str) -> int | None:
    """1-based line after which the guard goes, or None when there is no top-level st.set_page_config call."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            f = node.value.func
            if isinstance(f, ast.Attribute) and f.attr == "set_page_config":
                return node.end_lineno
    return None


def patch_source(source: str) -> str | None:
    """Patched text, or None when it already has the guard or cannot be patched."""
    if MARK in source:
        return None
    line = insertion_line(source)
    if line is None:
        return None
    lines = source.splitlines(keepends=True)
    nl = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    lines[line - 1] = lines[line - 1].rstrip("\r\n") + nl
    lines[line:line] = [g + nl for g in GUARD]
    return "".join(lines)


def targets(root: Path) -> list[Path]:
    out = [root / "dashboard" / "Home.py"] + sorted((root / "dashboard" / "pages").glob("*.py"))
    return [p for p in out if p.exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    manual = []
    for path in targets(args.root):
        src = path.read_text(encoding="utf-8")
        new = patch_source(src)
        if new is None:
            if MARK in src:
                print(f"ok        {path.relative_to(args.root)} (already protected)")
            else:
                print(f"MANUAL    {path.relative_to(args.root)} (no st.set_page_config call found)")
                manual.append(path)
            continue
        print(f"{'would patch' if args.dry_run else 'patched'}  {path.relative_to(args.root)}")
        if not args.dry_run:
            if not args.no_backup:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
            path.write_text(new, encoding="utf-8", newline="")
    if manual:
        print("\nAdd these two lines by hand, right after the page's first Streamlit command:\n  " + "\n  ".join(GUARD))
    return 0


if __name__ == "__main__":
    sys.exit(main())
