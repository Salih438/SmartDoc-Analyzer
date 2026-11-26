"""Evaluate optional phone photos with the same detection input as Scan."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.image_info import SCAN_IMAGE_EXTENSIONS, load_image_from_bytes, save_image
from src.document.perspective import four_point_transform, validate_manual_corners
from src.evaluation.metrics import corner_error, quad_iou
from src.evaluation.text_metrics import cer, wer
from src.ocr.engine import is_available, run_ocr
from src.pipeline import process_image
from src.scan import SCAN_PIPELINE_CONFIG


FIELDS = (
    "Dosya", "Durum", "KoseHata_px", "KoseHata_oran", "IoU", "CER", "WER",
    "Senaryo", "Belge_var", "Tespit", "Yanlis_kabul", "Aciklama",
)


def _read_label(path: Path) -> dict:
    label = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(label, dict):
        raise ValueError(f"{path.name}: JSON nesnesi bekleniyor.")
    return label


def _record(
    row: dict, image: np.ndarray, truth: np.ndarray | None, corners: np.ndarray | None,
    rectified: np.ndarray | None, photo: Path, output: Path, prefix: str,
) -> None:
    if truth is not None:
        row["IoU"] = f"{quad_iou(truth, corners, image.shape):.6f}"
        if corners is not None:
            pixels, fraction = corner_error(truth, corners)
            row.update(KoseHata_px=f"{pixels:.3f}", KoseHata_oran=f"{fraction:.6f}")
    if truth is not None or corners is not None:
        overlay = image.copy()
        for quad, color in ((truth, (0, 0, 255)), (corners, (0, 255, 0))):
            if quad is not None:
                cv2.polylines(overlay, [np.rint(quad).astype(np.int32)], True, color, 3)
        save_image(output / f"{prefix}_overlay.png", overlay)
    if rectified is None:
        return
    save_image(output / f"{prefix}_rectified.png", rectified)
    text_path = photo.with_suffix(".txt")
    if text_path.is_file() and is_available():
        try:
            expected = text_path.read_text(encoding="utf-8")
            predicted = run_ocr(rectified).text
        except (OSError, RuntimeError) as exc:
            row["Aciklama"] = f"OCR: {exc}"
        else:
            row.update(CER=f"{cer(expected, predicted):.6f}", WER=f"{wer(expected, predicted):.6f}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir: Path | None = None, output_dir: Path | None = None) -> None:
    data_dir = data_dir if data_dir is not None else ROOT / "data" / "test"
    output_dir = output_dir if output_dir is not None else ROOT / "results"
    automatic_rows = []
    manual_rows = []
    images = sorted(
        path for path in data_dir.glob("*") if path.is_file() and path.suffix.lower() in SCAN_IMAGE_EXTENSIONS
    )
    if not images:
        print(f"Değerlendirilecek fotoğraf bulunamadı: {data_dir}")
    for photo in images:
        row = {"Dosya": photo.name}
        automatic_rows.append(row)
        try:
            image = load_image_from_bytes(photo.read_bytes(), filename=photo.name)
            result = process_image(image, SCAN_PIPELINE_CONFIG)
        except (OSError, TypeError, ValueError, cv2.error) as exc:
            row.update(Durum="error", Aciklama=str(exc))
            continue
        found = result.detection
        row.update(Tespit=found.status, Aciklama=found.reason)
        annotation_path = photo.with_suffix(".corners.json")
        annotation = {}
        truth = None
        if annotation_path.is_file():
            try:
                annotation = _read_label(annotation_path)
                has_document = annotation.get("has_document", True)
                if not isinstance(has_document, bool) or (not has_document and "corners" in annotation):
                    raise ValueError("has_document doğru/yanlış olmalı. Belgesiz kareye köşe eklenmez.")
                if "corners" in annotation:
                    truth = validate_manual_corners(annotation["corners"], image.shape)
            except (OSError, TypeError, ValueError) as exc:
                row.update(Durum="etiket_hatasi", Aciklama=str(exc))
            else:
                row.update(Durum=found.status, Senaryo=annotation.get("scenario", ""), Belge_var=int(has_document))
                if not has_document:
                    row["Yanlis_kabul"] = int(found.status == "ok")
        else:
            row["Durum"] = "ground_truth_yok"
        _record(row, image, truth, found.corners, result.rectified_image, photo, output_dir / "real_eval", photo.stem)

        manual_path = photo.with_suffix(".manual.corners.json")
        if manual_path.is_file():
            manual = {key: row[key] for key in ("Dosya", "Senaryo", "Belge_var") if key in row}
            manual_rows.append(manual)
            try:
                corrections = _read_label(manual_path)
                corners = validate_manual_corners(corrections.get("corners"), image.shape)
                rectified, _ = four_point_transform(image, corners)
            except (OSError, TypeError, ValueError, cv2.error) as exc:
                manual.update(Durum="manual_error", Aciklama=str(exc))
            else:
                manual["Durum"] = "manual_ok"
                _record(manual, image, truth, corners, rectified, photo, output_dir / "real_eval", f"{photo.stem}_manual")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "real_eval.csv", automatic_rows)
    _write_csv(output_dir / "real_eval_manual.csv", manual_rows)
    negatives = [row for row in automatic_rows if row.get("Belge_var") == 0]
    false_accepts = sum(row.get("Yanlis_kabul", 0) for row in negatives)
    print(f"Otomatik: {len(automatic_rows)} | Manuel: {len(manual_rows)} | Belgesiz karelerde yanlış kabul: {false_accepts}/{len(negatives)}")
    print(f"CSV klasörü: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    arguments = parser.parse_args()
    run(arguments.data_dir, arguments.out_dir)
