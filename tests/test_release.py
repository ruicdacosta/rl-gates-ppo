"""Fast checks for the public demo, independent of GPU or training outputs."""
from pathlib import Path
import re

from motor_il.verify import ROOT, verify


def test_presentation_files():
    data = verify()
    assert data["dt"] == .01 and data["physics"] == .001
    assert [f.get("update") for f in data["flights"]] == [None, 8000, 150, 48, None]


def test_documentation_links():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for href in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if not href.startswith(("http:", "https:", "#")):
                target = path.parent / Path(href.split("#")[0])
                assert target.is_file(), f"{path.name} links to missing {href}"


def test_training_destinations():
    from motor_il.disturbance_train import IL, PPO
    for path in (IL, PPO):
        assert path.parent == Path("outputs/disturbance")
        assert (ROOT / "artifacts" / path.name).is_file()
