"""Extract and export simple, bordered document tables."""

from bisect import bisect_right
import csv
from io import BytesIO, StringIO
import re

import cv2
import numpy as np
from openpyxl import Workbook

from src.ocr.engine import run_ocr
from src.preprocessing.grayscale import to_grayscale


def _line_centres(counts: np.ndarray, minimum_coverage: float) -> list[int]:
    positions = np.flatnonzero(counts >= minimum_coverage)
    groups = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    return [round(float(group.mean())) for group in groups if len(group)]


def extract_table(image: np.ndarray, lang: str = "tur+eng") -> list[list[str]]:
    """Find the largest bordered table and assign OCR words by cell position."""
    gray = to_grayscale(image)
    height, width = gray.shape
    if min(height, width) < 24:
        raise ValueError("Tabloyu okumak için daha büyük bir görüntü kullanın.")
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    hlines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, width // 20)), np.uint8))
    vlines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(12, height // 20), 1), np.uint8))
    grid = cv2.bitwise_or(hlines, vlines)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for x, y, w, h in sorted(map(cv2.boundingRect, contours), key=lambda box: box[2] * box[3], reverse=True):
        if w < width * 0.16 or h < height * 0.07:
            continue
        rows = _line_centres(np.count_nonzero(hlines[y:y+h, x:x+w], axis=1), w * 0.55)
        cols = _line_centres(np.count_nonzero(vlines[y:y+h, x:x+w], axis=0), h * 0.55)
        if len(rows) >= 3 and len(cols) >= 2 and min(np.diff(rows).min(), np.diff(cols).min()) >= 8:
            break
    else:
        raise ValueError("Izgaralı bir tablo bulunamadı. Belgeyi düzeltin veya daha net bir fotoğraf kullanın.")
    if (len(rows) - 1) * (len(cols) - 1) > 2000:
        raise ValueError("Tablo çok büyük. Görüntüyü daha küçük tablo bölümlerine ayırın.")
    cells: list[list[list[str]]] = [[[] for _ in cols[1:]] for _ in rows[1:]]
    crop = gray[y:y+h, x:x+w].copy()
    # Perspective resampling leaves a gray fringe just outside each dark rule.
    rule_mask = cv2.dilate(grid[y:y+h, x:x+w], np.ones((3, 3), np.uint8))
    crop[rule_mask != 0] = 255
    for word in run_ocr(crop, lang=lang, psm=11).words:
        left, top, box_width, box_height = word.bbox
        row = bisect_right(rows, top + box_height / 2) - 1
        col = bisect_right(cols, left + box_width / 2) - 1
        if 0 <= row < len(cells) and 0 <= col < len(cells[row]):
            cells[row][col].append(word.text)
    return [[" ".join(cell) for cell in row] for row in cells]


def table_csv(rows: list[list[str]]) -> bytes:
    """Write UTF-8 CSV, keeping text that looks like a formula inert."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    for row in rows:
        writer.writerow(["'" + cell if cell.lstrip().startswith(("=", "+", "-", "@")) else cell for cell in row])
    return output.getvalue().encode("utf-8-sig")


def table_xlsx(rows: list[list[str]], *, convert_integers: bool = False) -> bytes:
    """Keep text literal and optionally convert unambiguous integers."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Tablo"
    for row_number, row in enumerate(rows, 1):
        for column, value in enumerate(row, 1):
            if convert_integers and re.fullmatch(r"0|-?[1-9][0-9]{0,14}", value):
                sheet.cell(row_number, column, int(value))
                continue
            cell = sheet.cell(row_number, column, value)
            cell.data_type = "s"
    output = BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()
