"""Photo diagnostics, split candidates and page similarity."""

import cv2
import numpy as np

from src.document.perspective import order_corners, validate_manual_corners
from src.preprocessing.grayscale import to_grayscale


def _small_gray(image: np.ndarray, limit: int) -> np.ndarray:
    gray = to_grayscale(image)
    height, width = gray.shape
    scale = min(1.0, limit / max(height, width))
    if scale == 1.0:
        return gray
    return cv2.resize(
        gray, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def photo_warnings(image: np.ndarray, corners: np.ndarray | None = None) -> tuple[str, ...]:
    """Return practical hints; the heuristics never prevent a scan."""
    gray = _small_gray(image, 700)
    warnings = []
    if corners is not None:
        height, width = image.shape[:2]
        x, y = np.asarray(corners).T
        if min(x.min(), width - 1 - x.max()) < width * 0.015 or min(
            y.min(), height - 1 - y.max(),
        ) < height * 0.015:
            warnings.append("Belge kenara çok yakın. Dört köşenin kadrajda olduğunu kontrol edin.")
    if float(np.mean(gray)) < 72:
        warnings.append("Çekim karanlık görünüyor. Işığı artırmayı deneyin.")
    if min(gray.shape) < 180 or float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 24:
        warnings.append("Ayrıntılar zayıf görünüyor. Yazıları yakınlaştırarak kontrol edin.")
    if 0.025 <= float(np.mean(gray >= 253)) <= 0.22:
        glare = np.uint8(gray >= 253)
        count, _, stats, _ = cv2.connectedComponentsWithStats(glare)
        if count > 1 and int(stats[1:, cv2.CC_STAT_AREA].max()) >= gray.size * 0.02:
            warnings.append("Parlak bir alan var. Yansımanın metni kapatmadığını kontrol edin.")
    return tuple(warnings)


def split_documents(image: np.ndarray, limit: int = 8) -> list[np.ndarray]:
    """Propose separated, convex document bounds in source-pixel coordinates."""
    gray = _small_gray(image, 1100)
    height, width = gray.shape
    if min(height, width) < 32:
        return []
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, light = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    candidates = []
    min_area, max_area = gray.size * 0.018, gray.size * 0.72
    for mask in (light, edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not min_area <= area <= max_area:
                continue
            hull = cv2.convexHull(contour)
            quad = cv2.approxPolyDP(hull, cv2.arcLength(hull, True) * 0.023, True)
            if len(quad) != 4 or area < cv2.contourArea(quad) * 0.70:
                continue
            corners = order_corners(quad)
            x, y = corners.T
            if x.min() <= 2 or y.min() <= 2 or x.max() >= width - 3 or y.max() >= height - 3:
                continue
            if np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).min() < 24:
                continue
            candidates.append((cv2.contourArea(corners), corners))
    picked = []
    for area, corners in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(cv2.intersectConvexConvex(corners, existing)[0] > min(area, old_area) * 0.30
               for old_area, existing in picked):
            continue
        picked.append((area, corners))
        if len(picked) >= limit:
            break
    scale = np.array([(image.shape[1] - 1) / (width - 1), (image.shape[0] - 1) / (height - 1)])
    picked.sort(key=lambda item: (int(item[1][:, 1].mean() / (height * 0.18)), item[1][:, 0].mean()))
    return [validate_manual_corners(corners * scale, image.shape) for _, corners in picked]


def page_fingerprint(image: np.ndarray) -> np.ndarray:
    """Downsample to a stable grayscale thumbnail for side-by-side comparisons."""
    return cv2.resize(to_grayscale(image), (32, 32), interpolation=cv2.INTER_AREA)


def similar_pages(first: np.ndarray, second: np.ndarray) -> bool:
    """Use luminance and edge agreement to limit false matches on blank pages."""
    if min(first.std(), second.std()) < 8:
        return False
    first_edges = np.diff(first.astype(np.int16), axis=1)
    second_edges = np.diff(second.astype(np.int16), axis=1)
    return (
        float(cv2.absdiff(first, second).mean()) <= 8
        and float(np.abs(first_edges - second_edges).mean()) <= 7
    )
