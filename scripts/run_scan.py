"""Tek görüntüyü veya klasördeki görüntüleri tarayıp PDF üretir."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.image_info import SCAN_IMAGE_EXTENSIONS, load_image_from_bytes
from src.export.pdf import images_to_pdf
from src.pipeline import process_image
from src.preprocessing.illumination import flatten_background
from src.scan import SCAN_MODES, SCAN_PIPELINE_CONFIG, ScanMode, make_scan


def _image_files(source: Path) -> list[Path]:
    """Dosya veya klasördeki görüntüleri Unicode uyumlu ve sıralı döndürür."""
    if source.is_file():
        if source.suffix.lower() not in SCAN_IMAGE_EXTENSIONS:
            raise ValueError(f"{source}: PNG, JPG veya JPEG olarak kaydedin.")
        return [source]
    if source.is_dir():
        return sorted(
            (path for path in source.rglob("*")
             if path.is_file() and path.suffix.lower() in SCAN_IMAGE_EXTENSIONS),
            key=lambda path: str(path).casefold(),
        )
    raise FileNotFoundError(f"Girdi yolu bulunamadı: {source}")


def run_scan(
    source: str | Path,
    pdf_path: str | Path,
    mode: ScanMode = "color",
    page_size: str = "a4",
    dpi: int = 300,
    allow_unrectified: bool = False,
) -> int:
    """Girdi dosyası/klasörünü işler ve tarama sayfalarını tek PDF'te birleştirir."""
    input_path = Path(source)
    files = _image_files(input_path)
    if not files:
        raise ValueError(f"İşlenecek fotoğraf bulunamadı: {input_path}")

    scans = []
    excluded = []
    for path in files:
        try:
            image = load_image_from_bytes(path.read_bytes(), filename=path.name)
            result = process_image(image, SCAN_PIPELINE_CONFIG)
            rectified = result.rectified_image is not None
            if not rectified and not allow_unrectified:
                raise ValueError(
                    f"Belge sınırı tespit edilemedi ({result.detection.status}: "
                    f"{result.detection.reason}). Tam görüntü için --allow-unrectified kullanın."
                )
            scan_source = result.rectified_image if rectified else image
            if mode != "original":
                scan_source = flatten_background(scan_source)
            scans.append(make_scan(
                scan_source, mode, inset_fraction=0.01 if rectified else 0.0,
                background_flattened=mode != "original",
            ))
        except (OSError, ValueError, TypeError, cv2.error) as exc:
            excluded.append(f"{path}: {exc}")

    if not scans:
        raise ValueError("\n".join(excluded))
    for message in excluded:
        print(f"PDF'e alınmadı: {message}", file=sys.stderr)
    images_to_pdf(scans, Path(pdf_path), page_size=page_size, dpi=dpi)  # type: ignore[arg-type]
    return len(scans)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Belge görüntülerini tarama PDF'ine dönüştür")
    parser.add_argument("input", help="Tek görüntü veya görüntü klasörü")
    parser.add_argument("--mode", choices=SCAN_MODES, default="color", help="Tarama çıktı modu")
    parser.add_argument("--pdf", required=True, help="Oluşturulacak PDF yolu")
    parser.add_argument("--page-size", choices=("a4", "fit"), default="a4")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--allow-unrectified", action="store_true",
        help="Belge tespiti başarısızsa tam görüntünün kullanılmasını açıkça onayla",
    )
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        count = run_scan(
            args.input, args.pdf, args.mode, args.page_size, args.dpi, args.allow_unrectified
        )
    except (OSError, TypeError, ValueError, cv2.error) as exc:
        parser.error(f"Tarama/PDF oluşturulamadı: {exc}")
    print(f"{count} görüntü PDF'e aktarıldı: {args.pdf}")


if __name__ == "__main__":
    main()
