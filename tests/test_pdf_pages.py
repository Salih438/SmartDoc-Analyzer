from contextlib import closing
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest

from app.workspace import UploadSource, queue_pages
from src.export.pdf_pages import (
    PDF_PREVIEW_EDGE, PdfInputError, PdfPageReference, count_pdf_pages, merge_pdf_pages, render_pdf_page,
)
from tests.pdf_samples import sample_pdf


def test_mixed_merge_keeps_pdf_text_size_rotation_and_order():
    data = sample_pdf(("PAGE ONE", 300, 500, 0), ("PAGE TWO", 450, 620, 90))
    other = sample_pdf(("SECOND DOCUMENT", 420, 290, 0))
    photo = np.full((180, 250, 3), 195, np.uint8)
    result, rejected = merge_pdf_pages([
        PdfPageReference(data, 1), photo, PdfPageReference(other, 0), PdfPageReference(data, 0),
    ], orientation="portrait")

    assert not rejected
    with closing(pdfium.PdfDocument(result)) as document:
        assert len(document) == 4
        for index, label, size, rotation in [
            (0, "PAGE TWO", (620, 450), 90),
            (2, "SECOND DOCUMENT", (420, 290), 0),
            (3, "PAGE ONE", (300, 500), 0),
        ]:
            with closing(document[index]) as page, closing(page.get_textpage()) as text:
                assert text.get_text_range().strip() == label
                assert page.get_size() == size
                assert page.get_rotation() == rotation
        assert document.get_page_size(1) == pytest.approx((595.2, 841.92), abs=1)


def test_pdf_count_does_not_render_and_preview_respects_rotation_and_size():
    data = sample_pdf(("LARGE PAGE", 2600, 1600, 90), ("SMALL PAGE", 200, 300, 0))
    assert count_pdf_pages(data) == 2
    rendered = render_pdf_page(data, 0)
    assert rendered.ndim == 3 and rendered.shape[2] == 3
    assert rendered.shape[0] > rendered.shape[1]
    assert max(rendered.shape[:2]) <= PDF_PREVIEW_EDGE
    assert rendered.dtype == np.uint8


def test_broken_and_password_locked_pdfs_have_distinct_errors():
    locked = Path(__file__).with_name("fixtures") / "locked.pdf"
    for data, reason in [(b"%PDF broken", "pdf_corrupt"), (locked.read_bytes(), "pdf_password")]:
        with pytest.raises(PdfInputError) as failure:
            count_pdf_pages(data)
        assert failure.value.reason == reason


def test_merge_can_report_unimportable_pages_and_keep_valid_ones():
    data = sample_pdf(("GOOD PAGE", 300, 500, 0))
    entries = [PdfPageReference(data, 9), PdfPageReference(b"broken PDF", 0), PdfPageReference(data, 0)]
    result, rejected = merge_pdf_pages(entries)
    assert rejected == (0, 1)
    assert count_pdf_pages(result) == 1


def test_queue_preserves_order_and_reports_large_pdf_range_without_expanding_every_page():
    sources = {
        "photo": UploadSource("photo.png", "photo.png", b"photo", "p"),
        "large": UploadSource("many.pdf", "many.pdf", b"pdf", "d", 100_000, True),
        "new": UploadSource("new.jpg", "new.jpg", b"new", "n"),
    }
    choices, overflow = queue_pages(sources, ["large_2", "photo_0"], {"large_1"}, 5)
    assert list(choices) == ["large_2", "photo_0", "large_0", "large_3", "large_4"]
    assert overflow == ["many.pdf · Sayfa 6–100000", "new.jpg"]
