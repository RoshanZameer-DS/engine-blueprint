"""Run: python -m pytest -q"""
import codecs
import re
from pathlib import Path

import numpy as np

import build

HERE = Path(__file__).parent


def test_drift_uses_only_past_cycles():
    x = np.random.default_rng(0).normal(size=(80, 3))
    full = build.drift(x, np.ones(3))
    np.testing.assert_allclose(build.drift(x[:50], np.ones(3)), full[:50])


def test_drift_is_zero_for_a_steady_engine():
    assert np.abs(build.drift(np.full((40, 2), 7.0), np.ones(2))).max() < 1e-9


def test_each_sensor_belongs_to_one_section():
    used = [s for sec in build.SECTIONS for s, _ in sec["sensors"]]
    assert len(used) == len(set(used))


def test_payload_covers_every_cycle():
    p = build.payload()
    assert len(p["engines"]) == 100
    for e in p["engines"]:
        assert len(e["pred"]) == e["life"]
        assert all(len(v) == e["life"] for v in e["drift"].values())


def test_page_is_self_contained_and_names_no_company():
    page = build.build().read_text(encoding="utf-8")
    assert "__DATA__" not in page
    assert not re.search(r"<(script|link)[^>]+(src|href)=[\"']https?:", page)
    # rot13, so this public file names nobody
    words = r"\b(" + codecs.encode("obrvat|nveohf|rzvengrf|rgvunq|dngne|vaqvtb|ebyyf|cengg|fnsena|psz", "rot13") + r")\b"
    assert not re.search(words, (HERE / "template.html").read_text(encoding="utf-8"), re.I)
