"""Regression checks for reports containing both valid and incomplete inputs."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import run_real_eval
from src.analysis.image_info import save_image
from src.evaluation.scenes import make_scene


def test_pipeline_csv_reports_empty_and_corrupt_inputs_and_continues(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    (source / "01-empty.png").touch()
    (source / "02-corrupt.png").write_bytes(b"not an image")
    scene, _ = make_scene(np.full((440, 340, 3), 245, dtype=np.uint8), "frontal_easy", seed=71)
    save_image(source / "03-valid.png", scene)
    output = tmp_path / "output"
    project = Path(__file__).resolve().parents[1]
    subprocess.run([
        sys.executable, str(project / "scripts" / "run_pipeline.py"),
        str(source), "--out-dir", str(output),
    ], check=True, capture_output=True)

    with (output / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Durum"] for row in rows] == ["error", "error", "ok"]
    assert "boş" in rows[0]["Uyarılar"]
    assert (output / "03-valid" / "03-valid_binary.png").is_file()


@pytest.mark.parametrize("annotated", ["a", "b"])
def test_real_eval_csv_has_same_columns_regardless_of_annotation_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, annotated: str,
) -> None:
    directory = tmp_path / "data" / "test"
    scene, corners = make_scene(np.full((440, 340, 3), 245, dtype=np.uint8), "frontal_easy", seed=71)
    for stem in ("a", "b"):
        save_image(directory / f"{stem}.jpg", scene)
    (directory / f"{annotated}.corners.json").write_text(
        json.dumps({"corners": corners.tolist()}), encoding="utf-8",
    )
    monkeypatch.setattr(run_real_eval, "ROOT", tmp_path)
    run_real_eval.run()

    with (tmp_path / "results" / "real_eval.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "Dosya", "Durum", "KoseHata_px", "KoseHata_oran", "IoU", "CER", "WER",
            "Senaryo", "Belge_var", "Tespit", "Yanlis_kabul", "Aciklama",
        ]
        rows = {Path(row["Dosya"]).stem: row for row in reader}
    assert float(rows[annotated]["KoseHata_oran"]) < 0.01
    unannotated = "b" if annotated == "a" else "a"
    assert rows[unannotated]["Durum"] == "ground_truth_yok"
    assert rows[unannotated]["KoseHata_oran"] == ""


def test_real_eval_reports_no_document_and_manual_geometry_separately(tmp_path: Path) -> None:
    directory = tmp_path / "input"
    output = tmp_path / "output"
    image = np.full((500, 400, 3), 240, dtype=np.uint8)
    corners = [[50, 60], [340, 60], [340, 440], [50, 440]]
    save_image(directory / "missed.png", image)
    (directory / "missed.corners.json").write_text(
        json.dumps({"corners": corners, "scenario": "shadow"}), encoding="utf-8",
    )
    (directory / "missed.manual.corners.json").write_text(
        json.dumps({"corners": corners}), encoding="utf-8",
    )
    sign, _ = make_scene(np.full((440, 340, 3), 245, dtype=np.uint8), "frontal_easy", seed=71)
    save_image(directory / "non_document_sign.png", sign)
    (directory / "non_document_sign.corners.json").write_text(
        json.dumps({"has_document": False, "scenario": "no_document"}), encoding="utf-8",
    )

    run_real_eval.run(directory, output)

    with (output / "real_eval.csv").open(encoding="utf-8", newline="") as handle:
        missed, negative = csv.DictReader(handle)
    assert missed["Tespit"] == "not_found"
    assert missed["IoU"] == "0.000000"
    assert missed["KoseHata_px"] == ""
    assert negative["Tespit"] == "ok"
    assert negative["Yanlis_kabul"] == "1"
    with (output / "real_eval_manual.csv").open(encoding="utf-8", newline="") as handle:
        manual, = csv.DictReader(handle)
    assert manual["Durum"] == "manual_ok"
    assert manual["Senaryo"] == "shadow"
    assert manual["KoseHata_px"] == "0.000"
    assert manual["IoU"] == "1.000000"
