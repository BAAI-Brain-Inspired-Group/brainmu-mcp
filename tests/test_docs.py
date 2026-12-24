"""Check local links and existing bookmarks in a checkout or unpacked source release."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
README_ANCHORS = {"installation", "tools", "rosetta", "fmri-reconstruction"}
BOOKMARKS = {
    "README.md": README_ANCHORS | {"archive"},
    "README_CN.md": README_ANCHORS | {"examples", "representations", "readouts", "cohort"},
    "docs/guide.md": set(),
    "docs/guide_CN.md": set(),
    "examples/README.md": {"representations", "readouts"},
}
ANCHOR = re.compile(r"""<a\s+id=["']([^"']+)["']""")


def links(text):
    yield from re.findall(r"\]\(([^\s)]+)", text)
    for attr, value in re.findall(r"""\b(href|src|srcset)\s*=\s*["']([^"']+)["']""", text):
        if attr == "srcset":
            for candidate in value.split(","):
                yield candidate.split()[0]
        else:
            yield value


@pytest.mark.parametrize("name", BOOKMARKS)
def test_document_links(name):
    page = ROOT / name
    text = page.read_text(encoding="utf-8")
    ids = ANCHOR.findall(text)
    assert len(ids) == len(set(ids)), f"Duplicate anchor in {name}"
    assert BOOKMARKS[name] <= set(ids)
    for link in links(text):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = (page.parent / unquote(url.path)).resolve() if url.path else page
        assert target.is_relative_to(ROOT) and target.exists(), f"{name} -> {link}"
        if url.fragment:
            assert unquote(url.fragment) in ANCHOR.findall(target.read_text(encoding="utf-8")), f"{name} -> {link}"
