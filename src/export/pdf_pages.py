"""Read PDF page metadata, render individual pages and import native pages."""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from io import BytesIO
import math
from threading import Lock

import numpy as np
import pypdfium2 as pdfium
from pypdfium2 import raw

from src.export.pdf import A4Orientation, images_to_pdf


# PDFium calls, including closing documents, must not overlap across sessions.
_PDFIUM_LOCK = Lock()
PDF_PREVIEW_EDGE = 1200
PDF_EXPORT_EDGE = 3000


class PdfInputError(ValueError):
    """A PDF that cannot be opened by the workspace."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class PdfPageReference:
    data: bytes = field(repr=False)
    index: int


def _open_pdf(data: bytes) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        kind = "pdf_password" if exc.err_code == raw.FPDF_ERR_PASSWORD else "pdf_corrupt"
        raise PdfInputError(kind) from exc


def count_pdf_pages(data: bytes) -> int:
    """Open the document and count pages without rendering them."""
    if not data:
        raise PdfInputError("upload_empty")
    with _PDFIUM_LOCK, closing(_open_pdf(data)) as document:
        count = len(document)
    if count == 0:
        raise PdfInputError("pdf_empty")
    return count


def render_pdf_page(
    data: bytes, index: int, *, max_edge: int = PDF_PREVIEW_EDGE,
) -> np.ndarray:
    """Render one page at up to 144 DPI to an opaque BGR image."""
    try:
        with _PDFIUM_LOCK, closing(_open_pdf(data)) as document, closing(document[index]) as page:
            width, height = page.get_size()
            if not all(math.isfinite(side) and side > 0 for side in (width, height)):
                raise PdfInputError("pdf_page_error")
            scale = min(2.0, math.nextafter(max_edge / max(width, height), 0.0))
            with closing(page.render(
                scale=scale, force_bitmap_format=raw.FPDFBitmap_BGR, fill_color=(255, 255, 255, 255),
            )) as bitmap:
                return bitmap.to_numpy().copy()
    except (IndexError, pdfium.PdfiumError) as exc:
        raise PdfInputError("pdf_page_error") from exc


def merge_pdf_pages(
    pages: list[PdfPageReference | np.ndarray], orientation: A4Orientation = "auto",
    *, dpi: int = 300, jpeg_quality: int = 95,
) -> tuple[bytes | None, tuple[int, ...]]:
    """Import source PDF pages and A4 photo pages, reporting unimportable positions."""
    photos = [page for page in pages if isinstance(page, np.ndarray)]
    if photos:
        photo_pdf = BytesIO()
        images_to_pdf(photos, photo_pdf, a4_orientation=orientation, dpi=dpi, jpeg_quality=jpeg_quality)
        photo_data = photo_pdf.getvalue()
    else:
        photo_data = b""

    rejected = []
    photo_index = 0
    with _PDFIUM_LOCK, ExitStack() as stack:
        target = stack.enter_context(closing(pdfium.PdfDocument.new()))
        documents = {}
        for position, entry in enumerate(pages):
            if isinstance(entry, PdfPageReference):
                data, index = entry.data, entry.index
            else:
                data, index = photo_data, photo_index
                photo_index += 1

            previous_count = len(target)
            try:
                key = id(data)
                if key not in documents:
                    documents[key] = stack.enter_context(closing(_open_pdf(data)))
                target.import_pages(documents[key], pages=[index])
                if len(target) != previous_count + 1:
                    raise PdfInputError("pdf_page_error")
            except (PdfInputError, pdfium.PdfiumError):
                while len(target) > previous_count:
                    target.del_page(len(target) - 1)
                rejected.append(position)
        if not len(target):
            return None, tuple(rejected)
        target_buffer = BytesIO()
        try:
            target.save(target_buffer)
        except pdfium.PdfiumError as exc:
            raise ValueError("PDF kaydedilemedi.") from exc
        return target_buffer.getvalue(), tuple(rejected)
