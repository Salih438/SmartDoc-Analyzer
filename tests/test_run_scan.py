"""Tek görüntü/klasör tarama CLI akışının testleri."""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytest

from scripts import run_scan as scan_cli
from scripts.run_scan import _image_files, run_scan
from src.analysis.image_info import load_image, save_image


def _scene(seed: int) -> np.ndarray:
    from src.evaluation.scenes import make_scene

    document = np.full((500, 360, 3), 245, dtype=np.uint8)
    cv2.putText(document, "CLI SCAN", (35, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3, cv2.LINE_AA)
    return make_scene(document, "frontal_easy", seed)[0]


def test_folder_images_are_sorted_case_insensitively(tmp_path: Path) -> None:
    save_image(tmp_path / "b.png", _scene(2))
    save_image(tmp_path / "A.png", _scene(1))

    assert [path.name for path in _image_files(tmp_path)] == ["A.png", "b.png"]


def test_run_scan_creates_multipage_pdf_for_unicode_folder(tmp_path: Path) -> None:
    folder = tmp_path / "Çalışma Belgeleri"
    folder.mkdir()
    save_image(folder / "belge_b.png", _scene(2))
    save_image(folder / "belge_a.png", _scene(1))
    output = tmp_path / "çıktı.pdf"

    count = run_scan(folder, output, mode="gray", page_size="fit", dpi=120)
    contents = output.read_bytes()

    assert count == 2
    assert contents.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b", contents)) == 2


def test_scan_rejects_empty_folder_and_does_not_create_pdf(tmp_path: Path) -> None:
    output = tmp_path / "empty.pdf"
    with pytest.raises(ValueError, match="fotoğraf bulunamadı"):
        run_scan(tmp_path, output)
    assert not output.exists()


@pytest.mark.parametrize("kind", ["exif", "gray16", "alpha"])
def test_web_and_cli_normalize_same_file(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import _decode_uploaded_image

    scene = _scene(71)
    if kind == "exif":
        path = tmp_path / "yönlü.jpeg"
        stored = Image.fromarray(scene[:, :, ::-1]).transpose(Image.Transpose.ROTATE_90)
        exif = stored.getexif()
        exif[274] = 6
        stored.save(path, quality=98, exif=exif)
        with Image.open(path) as jpeg:
            expected = np.asarray(ImageOps.exif_transpose(jpeg).convert("RGB"))[:, :, ::-1]
        assert load_image(path).shape[:2] == scene.shape[:2][::-1]
    elif kind == "gray16":
        path = tmp_path / "gri.png"
        gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        raw = gray.astype(np.uint16) * 257
        raw[0, :6] = (0, 128, 129, 256, 32768, 65535)
        save_image(path, raw)
        expected_gray = gray.copy()
        expected_gray[0, :6] = (0, 0, 1, 1, 128, 255)
        expected = cv2.cvtColor(expected_gray, cv2.COLOR_GRAY2BGR)
        assert load_image(path).dtype == np.uint16
    else:
        path = tmp_path / "saydam.png"
        alpha = np.full(scene.shape[:2], 255, dtype=np.uint8)
        alpha[0, :2] = (0, 128)
        scene[0, :2] = (10, 20, 30)
        save_image(path, np.dstack((scene, alpha)))
        expected = scene.copy()
        expected[0, :2] = ((255, 255, 255), (132, 137, 142))
        assert load_image(path).shape[2] == 4

    web = _decode_uploaded_image(path.read_bytes(), path.name)
    cli_images = []
    process = scan_cli.process_image

    def capture(image, config):
        cli_images.append(image)
        return process(image, config)

    monkeypatch.setattr(scan_cli, "process_image", capture)
    assert run_scan(path, tmp_path / "output.pdf", mode="original", allow_unrectified=True) == 1
    assert web.dtype == np.uint8
    np.testing.assert_array_equal(web, expected)
    np.testing.assert_array_equal(cli_images[0], web)


def test_scan_skips_bad_files_and_detected_failures_in_a_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    save_image(tmp_path / "02-valid.png", _scene(2))
    save_image(tmp_path / "03-valid.png", _scene(3))
    (tmp_path / "01-empty.png").touch()
    save_image(tmp_path / "04-uniform.png", np.full((130, 160), 125, dtype=np.uint8))
    output = tmp_path / "output.pdf"

    assert run_scan(tmp_path, output) == 2
    errors = capsys.readouterr().err
    assert "01-empty.png" in errors and "Dosya boş" in errors
    assert "04-uniform.png" in errors and "Belge sınırı tespit edilemedi" in errors
    assert len(re.findall(rb"/Type\s*/Page\b", output.read_bytes())) == 2
