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
    "examples/README_CN.md": {"representations", "readouts"},
    "skills/brainmu-neural-analysis/SKILL.md": set(),
}
if (ROOT / "AGENTS.md").exists():
    BOOKMARKS["AGENTS.md"] = set()
ANCHOR = re.compile(r"""<a\s+id=["']([^"']+)["']""")


def links(text):
    yield from re.findall(r"\[([^]]*)\]\(([^\s)]+)", text)
    for url, label in re.findall(r"""<a\s+href=["']([^"']+)["']>([^<]+)</a>""", text):
        yield label, url
    for attr, value in re.findall(r"""\b(src|srcset)\s*=\s*["']([^"']+)["']""", text):
        if attr == "srcset":
            for candidate in value.split(","):
                yield "", candidate.split()[0]
        else:
            yield "", value


@pytest.mark.parametrize("name", BOOKMARKS)
def test_document_links(name):
    page = ROOT / name
    text = page.read_text(encoding="utf-8")
    ids = ANCHOR.findall(text)
    assert len(ids) == len(set(ids)), f"Duplicate anchor in {name}"
    assert BOOKMARKS[name] <= set(ids)
    for label, link in links(text):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = (page.parent / unquote(url.path)).resolve() if url.path else page
        assert target.is_relative_to(ROOT) and target.exists(), f"{name} -> {link}"
        # Cross-language navigation must be explicit, including in HTML menus.
        if target.suffix == ".md" and target != page:
            chinese = target.stem.endswith("_CN")
            if chinese != page.stem.endswith("_CN"):
                markers = ("中文",) if chinese else ("English", "英文")
                assert any(word in label for word in markers), f"{name} -> {link} ({label})"
        if url.fragment:
            assert unquote(url.fragment) in ANCHOR.findall(target.read_text(encoding="utf-8")), f"{name} -> {link}"
