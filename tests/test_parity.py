"""The browser demo and the Python package must agree."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from fakejob import data
from fakejob.model import analyse

TRICKY = [
    "",
    "Café “Zürich” — pay ₹1,500 to confirm\u00a0your seat. Don’t wait!",
    "İstanbul KELVIN \u212a intern <b>bold</b> https://x.io/a?b=1 me@gmail.com +91 98765-43210",
    "Rs. 500 fee. No. 1 company Pvt. Ltd. Send your Aadhaar card\n\nWhatsApp us now",
    "#URL_0a1b# #EMAIL_ff# #PHONE_12# $5,000/week 😀 日本語",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_engine_matches_python():
    texts = TRICKY + data.load()["text"].iloc[::45].tolist()
    script = Path(__file__).with_name("parity.mjs")
    done = subprocess.run(
        ["node", str(script)], input=json.dumps(texts), capture_output=True, text=True, check=True
    )
    for text, browser in zip(texts, json.loads(done.stdout), strict=True):
        python = analyse(text)
        assert browser["verdict"] == python["verdict"], text[:80]
        assert browser["flags"] == python["flags"], text[:80]
        assert browser["model"]["band"] == python["model"]["band"], text[:80]
        assert browser["model"]["known_words"] == python["model"]["known_words"], text[:80]
        assert browser["model"]["score"] == pytest.approx(python["model"]["score"], abs=1e-3)
