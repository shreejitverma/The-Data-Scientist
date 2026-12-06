"""Tests for tools/vault.py: parsing, flashcards, links, style and the solid-note contract."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from tools import vault

SOLID_CONCEPT = textwrap.dedent(
    """\
    ---
    type: concept
    level: core
    track: [ml]
    status: solid
    prereqs: []
    est_hours: 2
    sources: [A book]
    ---

    # Title

    ## TL;DR

    - point

    ## Learning objectives

    - objective

    ## Core concepts

    Text with `a[::2]` in inline code is fine.

    ```python
    x = a[::2]
    ```

    ## Worked examples

    Example.

    ## Pitfalls

    - pitfall

    ## Flashcards

    #flashcards/ds/ml

    {cards}

    ## Connections

    - [Other](02-Other.md)

    ## Further reading

    - A book
    """
)


def cards(n: int) -> str:
    return "\n\n".join(f"Question {i}?\n?\nAnswer {i}." for i in range(n))


class VaultTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(vault, "ROOT", self.root)
        self.patch.start()
        self.sec = self.root / "08-Machine-Learning-Foundations"
        self.sec.mkdir()
        moc = "---\ntype: moc\nstatus: solid\nsources: []\n---\n\n# S\n"
        (self.sec / "README.md").write_text(moc)
        (self.sec / "02-Other.md").write_text(SOLID_CONCEPT.format(cards=cards(6)))

    def tearDown(self) -> None:
        self.patch.stop()
        self.tmp.cleanup()

    def run_check(self, name: str, text: str) -> vault.Report:
        path = self.sec / name
        path.write_text(text)
        notes = vault.load_notes(self.root)
        ids = {n.id: n for n in notes if vault.NOTE_RE.match(n.path.name) and n.meta}
        rep = vault.Report()
        note = next(n for n in notes if n.path == path)
        vault.check_note(note, ids, rep)
        return rep


class ParsingTests(unittest.TestCase):
    def test_frontmatter_lists_numbers_and_strings(self) -> None:
        meta, body = vault.parse_frontmatter(
            "---\ntype: concept\nprereqs: [a, b]\nest_hours: 2.5\nempty: []\n---\n# T\n"
        )
        self.assertEqual(meta["prereqs"], ["a", "b"])
        self.assertEqual(meta["est_hours"], 2.5)
        self.assertEqual(meta["empty"], [])
        self.assertEqual(body, "# T\n")

    def test_no_frontmatter(self) -> None:
        self.assertEqual(vault.parse_frontmatter("# T\n"), (None, "# T\n"))

    def test_count_cards_valid_and_malformed(self) -> None:
        n, problems = vault.count_cards("#flashcards/ds/ml\n\n" + cards(3))
        self.assertEqual((n, problems), (3, []))
        n, problems = vault.count_cards("Question without separator\nAnswer")
        self.assertEqual(n, 0)
        self.assertEqual(len(problems), 1)

    def test_strip_code_tracks_fences(self) -> None:
        flags = [code for _, _, code in vault.strip_code("a\n```\nb\n```\nc")]
        self.assertEqual(flags, [False, True, True, True, False])


class NoteTests(VaultTestCase):
    def test_solid_concept_passes(self) -> None:
        rep = self.run_check("03-Good.md", SOLID_CONCEPT.format(cards=cards(6)))
        self.assertEqual(rep.errors, [])

    def test_comment_in_code_is_not_a_heading(self) -> None:
        text = SOLID_CONCEPT.format(cards=cards(6)).replace("x = a[::2]", "# a comment\nx = 1")
        rep = self.run_check("03-Comment.md", text)
        self.assertEqual(rep.warnings, [])

    def test_too_few_cards(self) -> None:
        rep = self.run_check("03-Few.md", SOLID_CONCEPT.format(cards=cards(2)))
        self.assertTrue(any("2 flashcards" in e for e in rep.errors), rep.errors)

    def test_missing_section(self) -> None:
        text = SOLID_CONCEPT.format(cards=cards(6)).replace("## Pitfalls\n", "## Traps\n")
        rep = self.run_check("03-Missing.md", text)
        self.assertTrue(any("missing sections" in e for e in rep.errors), rep.errors)

    def test_unknown_prereq(self) -> None:
        text = SOLID_CONCEPT.format(cards=cards(6)).replace("prereqs: []", "prereqs: [nope]")
        rep = self.run_check("03-Prereq.md", text)
        self.assertTrue(any("prereq 'nope'" in e for e in rep.errors), rep.errors)

    def test_known_prereq(self) -> None:
        text = SOLID_CONCEPT.format(cards=cards(6)).replace("prereqs: []", "prereqs: [other]")
        rep = self.run_check("03-Prereq.md", text)
        self.assertEqual(rep.errors, [])

    def test_style_errors(self) -> None:
        bad = SOLID_CONCEPT.format(cards=cards(6)).replace(
            "- point",
            "- point — dash\n- [[Wiki]]\n- Term:: definition\n- [broken](nowhere.md)",
        )
        rep = self.run_check("03-Bad.md", bad)
        text = "\n".join(rep.errors)
        for needle in ["em dash", "wikilink", "'::'", "broken link nowhere.md"]:
            self.assertIn(needle, text)

    def test_double_colon_in_table_row(self) -> None:
        bad = SOLID_CONCEPT.format(cards=cards(6)).replace(
            "- point", "- point\n\n| Term | Meaning |\n| --- | --- |\n| Term:: definition | x |"
        )
        rep = self.run_check("03-Table.md", bad)
        self.assertTrue(any("'::'" in e for e in rep.errors), rep.errors)

    def test_sibling_link_verified_against_clone(self) -> None:
        clone = self.root / "QP"
        (clone / "01-Probability").mkdir(parents=True)
        (clone / "01-Probability" / "README.md").write_text("x")
        good = "https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/README.md"
        bad = "https://github.com/shreejitverma/The-Quant-Prep/blob/main/99-Nope/README.md"
        with mock.patch.dict(vault.SIBLINGS, {"The-Quant-Prep": str(clone)}):
            rep = vault.Report()
            vault.check_link(self.sec / "x.md", good, "loc", rep)
            self.assertEqual(rep.errors, [])
            vault.check_link(self.sec / "x.md", bad, "loc", rep)
            self.assertEqual(len(rep.errors), 1)


class IndexTests(VaultTestCase):
    def test_index_fills_moc_block_and_is_idempotent(self) -> None:
        readme = self.sec / "README.md"
        readme.write_text(readme.read_text() + f"\n{vault.MOC_START}\n{vault.MOC_END}\n")
        self.assertEqual(vault.index(write=True), ["08-Machine-Learning-Foundations/README.md"])
        self.assertIn("[Title](02-Other.md)", readme.read_text())
        self.assertEqual(vault.index(write=False), [])


if __name__ == "__main__":
    unittest.main()
