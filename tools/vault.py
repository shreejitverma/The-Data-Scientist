"""Check and index The-Data-Scientist Obsidian vault.

Usage (from the repo root):
    python3 tools/vault.py check            # frontmatter, sections, links, flashcards, style
    python3 tools/vault.py check --strict   # also fail on warnings
    python3 tools/vault.py index            # regenerate section README tables and the Home catalog
    python3 tools/vault.py index --check    # exit 1 if any generated block is stale
    python3 tools/vault.py stats            # note counts by section and status

Standard library only. The rules it enforces are documented in 00-Start-Here/Note-Conventions.md.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SECTION_RE = re.compile(r"^(\d{2})-[A-Za-z0-9-]+$")
NOTE_RE = re.compile(r"^(\d{2})-(.+)\.md$")
ARCHIVE = "90-Archive"

TYPES = {"concept", "problem-set", "case-study", "guide", "reference", "moc"}
TOPIC_TYPES = {"concept", "problem-set", "case-study"}
LEVELS = {"foundation", "core", "advanced"}
TRACKS = {"analyst", "product", "ml"}
STATUSES = {"seed", "draft", "solid", "canonical"}

REQUIRED_SECTIONS = {
    "concept": [
        "TL;DR",
        "Learning objectives",
        "Core concepts",
        "Worked examples",
        "Pitfalls",
        "Flashcards",
        "Connections",
        "Further reading",
    ],
    "problem-set": ["TL;DR", "Problems", "Flashcards", "Connections", "Further reading"],
    "case-study": [
        "TL;DR",
        "Problem",
        "Data",
        "Approach",
        "Results",
        "Lessons",
        "Connections",
        "Further reading",
    ],
}
MIN_CARDS = {"concept": 6, "problem-set": 6}

# Sibling vaults: absolute GitHub links into them are verified against a local clone.
SIBLINGS = {
    "The-Quant-Prep": os.environ.get("QP_REPO", str(ROOT.parent / "The-Quant-Prep")),
    "The-Distinguished-Engineer": os.environ.get(
        "TDE_REPO", str(ROOT.parent / "The-Distinguished-Engineer")
    ),
    "The-Data-Engineer": os.environ.get("TDENG_REPO", str(ROOT.parent / "The-Data-Engineer")),
}
SIBLING_URL = re.compile(
    r"https://github\.com/shreejitverma/(The-Quant-Prep|The-Distinguished-Engineer|The-Data-Engineer)"
    r"(?:/(?:blob|tree)/main/([^\s)#>]*))?"
)
LINK_RE = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
WIKILINK_RE = re.compile(r"(?<!`)\[\[[^\]]+\]\]")
EMOJI_RE = re.compile(
    "[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f000-\U0001f2ff\U0001f900-\U0001f9ff]"
)
EM_DASH = "—"
FLASHCARD_TAG = re.compile(r"^#flashcards/ds/[a-z0-9-]+\s*$")
MOC_START = "<!-- vault:moc:start -->"
MOC_END = "<!-- vault:moc:end -->"
CAT_START = "<!-- vault:catalog:start -->"
CAT_END = "<!-- vault:catalog:end -->"


@dataclass
class Note:
    path: Path
    meta: dict
    body: str
    errors: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        m = NOTE_RE.match(self.path.name)
        return (m.group(2) if m else self.path.stem).lower()

    @property
    def rel(self) -> str:
        return self.path.relative_to(ROOT).as_posix()


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")


def parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [x.strip() for x in inner.split(",") if x.strip()] if inner else []
    if re.fullmatch(r"-?\d+(\.\d+)?", raw):
        return float(raw) if "." in raw else int(raw)
    return raw


def parse_frontmatter(text: str) -> tuple[dict | None, str]:
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---\n", 4)
    if end < 0:
        return None, text
    meta = {}
    for line in text[4:end].splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        meta[key.strip()] = parse_value(value.split(" #")[0])
    return meta, text[end + 5 :]


def sections(root: Path | None = None) -> list[Path]:
    root = root or ROOT
    return sorted(p for p in root.iterdir() if p.is_dir() and SECTION_RE.match(p.name))


def vault_markdown(root: Path | None = None) -> list[Path]:
    root = root or ROOT
    files = []
    for sec in sections(root):
        if sec.name == ARCHIVE:
            continue
        files.extend(p for p in sec.rglob("*.md") if "code" not in p.relative_to(sec).parts)
    files.extend(p for p in [root / "README.md", root / "CLAUDE.md"] if p.exists())
    files.extend(sorted((root / "Templates").glob("*.md")) if (root / "Templates").exists() else [])
    return files


def load_notes(root: Path | None = None) -> list[Note]:
    root = root or ROOT
    notes = []
    for path in vault_markdown(root):
        text = path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(text)
        notes.append(Note(path, meta or {}, body if meta is not None else text))
    return notes


def strip_code(text: str) -> list[tuple[int, str, bool]]:
    """Yield (line number, line, inside_code) for every line, tracking fenced code blocks."""
    out, fence = [], None
    for i, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if marker:
            if fence is None:
                fence = marker.group(1)[0] * len(marker.group(1))
                out.append((i, line, True))
                continue
            if stripped.startswith(fence):
                fence = None
                out.append((i, line, True))
                continue
        out.append((i, line, fence is not None))
    return out


def inline_code_free(line: str) -> str:
    return re.sub(r"`[^`]*`", "", line)


def headings(body: str, level: int = 2) -> list[str]:
    prefix = "#" * level + " "
    return [
        ln[len(prefix) :].strip()
        for _, ln, code in strip_code(body)
        if not code and ln.startswith(prefix)
    ]


def section_text(body: str, title: str) -> str:
    lines, grab = [], False
    for _, ln, code in strip_code(body):
        if not code and ln.startswith("## "):
            if grab:
                break
            grab = ln[3:].strip() == title
            continue
        if grab:
            lines.append(ln)
    return "\n".join(lines)


def count_cards(text: str) -> tuple[int, list[str]]:
    """Count multi-line spaced-repetition cards: question lines, a lone '?', answer lines."""
    problems, cards = [], 0
    blocks = re.split(r"\n\s*\n", text.strip())
    for block in blocks:
        lines = [ln for ln in block.splitlines()]
        if not lines or FLASHCARD_TAG.match(lines[0].strip()):
            continue
        seps = [i for i, ln in enumerate(lines) if ln.strip() == "?"]
        if len(seps) != 1 or seps[0] == 0 or seps[0] == len(lines) - 1:
            problems.append(f"malformed card near: {lines[0][:60]!r}")
            continue
        cards += 1
    return cards, problems


def check_note(note: Note, ids: dict[str, Note], rep: Report) -> None:
    where = note.rel
    is_readme = note.path.name == "README.md"
    in_section = len(note.path.relative_to(ROOT).parts) > 1 and SECTION_RE.match(
        note.path.relative_to(ROOT).parts[0]
    )
    if note.path.parent.name == "Templates" or note.path.parent == ROOT:
        meta_required = False
    else:
        meta_required = bool(in_section)
    m = note.meta
    if meta_required:
        if not m:
            rep.err(where, "missing frontmatter")
            return
        t = m.get("type")
        if t not in TYPES:
            rep.err(where, f"type {t!r} not in {sorted(TYPES)}")
        if m.get("status") not in STATUSES:
            rep.err(where, f"status {m.get('status')!r} not in {sorted(STATUSES)}")
        if "sources" not in m:
            rep.err(where, "missing sources")
        if t in TOPIC_TYPES and not NOTE_RE.match(note.path.name):
            rep.err(where, "note file name needs an NN- order prefix")
        if t in TOPIC_TYPES:
            if m.get("level") not in LEVELS:
                rep.err(where, f"level {m.get('level')!r} not in {sorted(LEVELS)}")
            tracks = m.get("track")
            if not isinstance(tracks, list) or not tracks or set(tracks) - TRACKS:
                rep.err(where, f"track must be a non-empty list from {sorted(TRACKS)}")
            if not isinstance(m.get("est_hours"), (int, float)):
                rep.err(where, "est_hours must be a number")
            prereqs = m.get("prereqs", [])
            if not isinstance(prereqs, list):
                rep.err(where, "prereqs must be an inline list")
            else:
                for p in prereqs:
                    if p not in ids:
                        rep.err(where, f"prereq {p!r} is not a note id in this vault")
            if m.get("status") in {"solid", "canonical"}:
                required = REQUIRED_SECTIONS[t]
                found = headings(note.body)
                missing = [s for s in required if s not in found]
                if missing:
                    rep.err(where, f"solid {t} missing sections: {missing}")
                else:
                    order = [found.index(s) for s in required]
                    if order != sorted(order):
                        rep.err(where, f"sections out of order; expected {required}")
                if t in MIN_CARDS:
                    fc = section_text(note.body, "Flashcards")
                    first = next((ln.strip() for ln in fc.splitlines() if ln.strip()), "")
                    if not FLASHCARD_TAG.match(first):
                        rep.err(
                            where,
                            "Flashcards section must start with a #flashcards/ds/<deck> tag line",
                        )
                    n, problems = count_cards(fc)
                    for p in problems:
                        rep.err(where, p)
                    if n < MIN_CARDS[t]:
                        rep.err(where, f"{n} flashcards, need at least {MIN_CARDS[t]}")
        h1 = [ln for _, ln, code in strip_code(note.body) if not code and ln.startswith("# ")]
        if len(h1) != 1 and not is_readme:
            rep.warn(where, "expected exactly one H1 title")
    check_text(note, rep)


def check_text(note: Note, rep: Report) -> None:
    where = note.rel
    for lineno, line, code in strip_code(note.body):
        loc = f"{where}:{lineno}"
        if EM_DASH in line:
            rep.err(loc, "em dash; use a plain '-'")
        if EMOJI_RE.search(line):
            rep.err(loc, "emoji")
        if code:
            continue
        prose = inline_code_free(line)
        if "<!--SR:" in prose:
            rep.warn(loc, "spaced-repetition review state committed; it is personal to the reader")
        if "::" in prose and not prose.lstrip().startswith("|"):
            rep.err(loc, "'::' outside code is parsed as a flashcard by Spaced Repetition")
        if WIKILINK_RE.search(prose):
            rep.err(loc, "wikilink; use a relative Markdown link so it also works on GitHub")
        for target in [t for _, t in LINK_RE.findall(prose)] + IMG_RE.findall(prose):
            check_link(note.path, target, loc, rep)


def check_link(src: Path, target: str, loc: str, rep: Report) -> None:
    target = target.strip("<>")
    if target.startswith(("http://", "https://")):
        m = SIBLING_URL.match(target)
        if m:
            repo, sub = m.group(1), m.group(2)
            clone = Path(SIBLINGS[repo])
            if not clone.exists():
                rep.warn(loc, f"cannot verify {repo} link: no local clone at {clone}")
            elif sub and not (clone / unquote(sub).rstrip("/")).exists():
                rep.err(loc, f"{repo} has no {unquote(sub)}")
        elif "github.com/shreejitverma/The-Data-Scientist" in target:
            rep.err(loc, "link inside this vault with a relative path, not a GitHub URL")
        return
    if target.startswith(("mailto:", "#", "obsidian:")):
        return
    path = unquote(target.split("#")[0])
    if not path:
        return
    resolved = (src.parent / path).resolve()
    if not resolved.exists():
        rep.err(loc, f"broken link {target}")


def cmd_check(args) -> int:
    rep = Report()
    notes = load_notes()
    ids: dict[str, Note] = {}
    for n in notes:
        if NOTE_RE.match(n.path.name) and n.meta:
            if n.id in ids:
                rep.err(n.rel, f"duplicate note id {n.id!r} (also {ids[n.id].rel})")
            ids[n.id] = n
    for n in notes:
        check_note(n, ids, rep)
    for sec in sections():
        if sec.name != ARCHIVE and not (sec / "README.md").exists():
            rep.err(sec.name, "section has no README.md")
    stale = index(write=False)
    for s in stale:
        rep.err(s, "generated block is stale; run python3 tools/vault.py index")
    for w in rep.warnings:
        print(f"warning: {w}")
    for e in rep.errors:
        print(f"error: {e}")
    print(f"check: {len(notes)} files, {len(rep.errors)} errors, {len(rep.warnings)} warnings")
    if rep.errors or (args.strict and rep.warnings):
        return 1
    return 0


def section_notes(sec: Path) -> list[Note]:
    out = []
    for p in sorted(sec.glob("*.md")):
        if NOTE_RE.match(p.name):
            meta, body = parse_frontmatter(p.read_text(encoding="utf-8"))
            out.append(Note(p, meta or {}, body))
    return out


def title_of(note: Note) -> str:
    m = re.search(r"^# (.+)$", note.body, re.M)
    return m.group(1).strip() if m else note.path.stem


def moc_table(sec: Path) -> str:
    rows = [
        "| # | Note | Type | Level | Status | Hours | Prerequisites |",
        "| :-- | :-- | :-- | :-- | :-- | --: | :-- |",
    ]
    ids = {n.id: n for s in sections() if s.name != ARCHIVE for n in section_notes(s)}
    for n in section_notes(sec):
        num = NOTE_RE.match(n.path.name).group(1)
        pre = []
        for p in n.meta.get("prereqs", []) or []:
            target = ids.get(p)
            if target:
                rel = os.path.relpath(target.path, sec).replace(os.sep, "/")
                pre.append(f"[{title_of(target)}]({rel.replace(' ', '%20')})")
        hours = n.meta.get("est_hours", "")
        rows.append(
            f"| {num} | [{title_of(n)}]({n.path.name}) | {n.meta.get('type', '')} "
            f"| {n.meta.get('level', '')} "
            f"| {n.meta.get('status', '')} | {hours} | {', '.join(pre)} |"
        )
    total = sum(float(n.meta.get("est_hours", 0) or 0) for n in section_notes(sec))
    rows.append("")
    rows.append(f"{len(section_notes(sec))} notes, about {total:g} hours of focused study.")
    return "\n".join(rows)


def catalog() -> str:
    rows = ["| Section | Notes | Solid | Hours |", "| :-- | --: | --: | --: |"]
    for sec in sections():
        if sec.name == ARCHIVE or sec.name.startswith("00-"):
            continue
        ns = section_notes(sec)
        solid = sum(1 for n in ns if n.meta.get("status") in {"solid", "canonical"})
        hours = sum(float(n.meta.get("est_hours", 0) or 0) for n in ns)
        rows.append(f"| [{sec.name}]({sec.name}/README.md) | {len(ns)} | {solid} | {hours:g} |")
    return "\n".join(rows)


def replace_block(text: str, start: str, end: str, content: str) -> str | None:
    i, j = text.find(start), text.find(end)
    if i < 0 or j < 0 or j < i:
        return None
    return text[: i + len(start)] + "\n" + content + "\n" + text[j:]


def index(write: bool) -> list[str]:
    stale = []
    targets = [
        (sec / "README.md", MOC_START, MOC_END, moc_table(sec))
        for sec in sections()
        if sec.name not in {ARCHIVE} and not sec.name.startswith("00-")
    ]
    targets.append((ROOT / "README.md", CAT_START, CAT_END, catalog()))
    targets.append(
        (ROOT / "00-Start-Here" / "Home.md", CAT_START, CAT_END, catalog().replace("](", "](../"))
    )
    for path, start, end, content in targets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        new = replace_block(text, start, end, content)
        if new is None:
            continue
        if new != text:
            stale.append(path.relative_to(ROOT).as_posix())
            if write:
                path.write_text(new, encoding="utf-8")
    return stale


def cmd_index(args) -> int:
    stale = index(write=not args.check)
    for s in stale:
        print(("stale: " if args.check else "updated: ") + s)
    return 1 if (args.check and stale) else 0


def cmd_stats(_args) -> int:
    total: dict[str, int] = {}
    for sec in sections():
        if sec.name == ARCHIVE:
            continue
        ns = section_notes(sec)
        counts: dict[str, int] = {}
        for n in ns:
            s = n.meta.get("status", "?")
            counts[s] = counts.get(s, 0) + 1
            total[s] = total.get(s, 0) + 1
        print(
            f"{sec.name:45s} {len(ns):3d}  "
            + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )
    print("total: " + " ".join(f"{k}={v}" for k, v in sorted(total.items())))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--strict", action="store_true")
    c.set_defaults(func=cmd_check)
    i = sub.add_parser("index")
    i.add_argument("--check", action="store_true")
    i.set_defaults(func=cmd_index)
    s = sub.add_parser("stats")
    s.set_defaults(func=cmd_stats)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
