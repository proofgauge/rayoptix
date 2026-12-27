"""Check exported teaching diagrams with small, synthetic benches."""

import base64
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from rayoptix import cli, renderer
from rayoptix.studio import render_studio_payload


def test_edited_preview_and_trace_match_cli(tmp_path, capsys):
    options = ["newton-prism", "--rays", "1", "--angle", "4", "--width", "1.2"]
    data = render_studio_payload("newton-prism", rays=1, angle=4, width=1.2, size=(320, 180))
    assert cli.main(["trace", *options, "--json"]) == 0
    assert data["trace"] == json.loads(capsys.readouterr().out)
    assert data["trace"]["power"] == data["power"]
    assert data["trace"]["measurements"]["fan_450_650_deg"] == pytest.approx(5.268287)
    assert dict(data["telemetry"])["fan 450–650 nm"] == "5.27°"

    path = tmp_path / "nested" / "edited.png"
    assert cli.main(["render", *options, "--width-px", "320", "--height-px", "180", "-o", str(path)]) == 0
    assert path.read_bytes() == base64.b64decode(data["image"])
    with Image.open(path) as chart:
        assert chart.size == (320, 180)
        chart.verify()


def test_small_doublet_insets_fit_below_readings(monkeypatch):
    original = ImageDraw.ImageDraw.text
    boxes = {}

    def record(draw, xy, text, *args, **kw):
        if text in ("1.50", "singlet focus ×6", "doublet focus ×6"):
            box = draw.textbbox(xy, text, font=kw["font"])
            assert 0 <= box[0] < box[2] <= draw._image.width
            assert 0 <= box[1] < box[3] <= draw._image.height
            boxes[text] = box
        return original(draw, xy, text, *args, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    img = renderer.render_frame("achromat-doublet", 320, 180, dispersion=1.5, ray_count=1)
    assert img.size == (320, 180)
    assert boxes["1.50"][3] < boxes["singlet focus ×6"][1] < boxes["doublet focus ×6"][1]


@pytest.mark.parametrize("args", [["render", "newton-prism"], ["sheet"]])
@pytest.mark.parametrize("competing", [False, True])
def test_stills_keep_prior_file_or_newer_edit(tmp_path, monkeypatch, args, competing):
    path = tmp_path / "chart.png"
    path.write_bytes(b"prior")
    tiny = Image.new("RGB", (16, 9))
    monkeypatch.setattr(cli, "render_scene", lambda *a, **kw: tiny)
    monkeypatch.setattr(renderer, "_proof_sheet", lambda *a: tiny)

    def interrupted(dest, **kw):
        Path(dest).write_bytes(b"partial")
        if competing:
            path.write_bytes(b"other edit")
        else:
            raise OSError("no space")

    monkeypatch.setattr(tiny, "save", interrupted)
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "-o", str(path)])
    assert exc.value.code == 2
    assert path.read_bytes() == (b"other edit" if competing else b"prior")
    assert list(tmp_path.iterdir()) == [path]


def test_render_rejects_link_before_simulation(tmp_path, monkeypatch):
    path = tmp_path / "diagram.png"
    path.write_bytes(b"prior")
    alias = tmp_path / "also.png"
    try:
        alias.symlink_to(path)
    except OSError:
        pytest.skip("Symlinks unavailable")
    monkeypatch.setattr(cli, "render_scene", lambda *a, **kw: pytest.fail("unexpected render"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", "newton-prism", "-o", str(alias)])
    assert exc.value.code == 2 and path.read_bytes() == b"prior"
