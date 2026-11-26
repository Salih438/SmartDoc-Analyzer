import cv2
import numpy as np
import pytest

from app.workspace import PhotoAdjustment
from src.document.perspective import validate_manual_corners
from tests.pdf_samples import sample_pdf
from tests.test_streamlit_app import _app_test, _prepare


@pytest.mark.parametrize(
    ("corners", "message"),
    [
        ([(15, 20), (70, 20), (70, 20), (15, 70)], "farklı noktalar"),
        ([(15, 20), (100, 20), (70, 70), (15, 70)], "sınırları içinde"),
        ([(15, 20), (70, 70), (70, 20), (15, 70)], "kesişmemeli"),
        ([(15, 20), (70, 20), (70, 24), (15, 24)], "çok dar"),
        ([(15, 20), (70, 20), (70, 70)], "dört geçerli"),
    ],
)
def test_invalid_manual_corners_raise_clear_error(corners, message):
    with pytest.raises(ValueError, match=message):
        validate_manual_corners(corners, (100, 100, 3))


def test_manual_corners_accept_either_winding_and_order_for_warp():
    canonical = [(15, 20), (70, 20), (70, 70), (15, 70)]
    np.testing.assert_array_equal(validate_manual_corners(canonical[::-1], (100, 100)), canonical)


def test_manual_edits_refresh_downloads_and_stay_attached_to_photo():
    app = _app_test().run()
    image = np.full((330, 420, 3), 240, dtype=np.uint8)
    encoded, upload = cv2.imencode(".png", image)
    assert encoded
    pdf = sample_pdf(("KEEP TEXT", 310, 430, 0))
    app.file_uploader[0].set_value([
        ("a-photo.png", upload.tobytes(), "image/png"), ("z-native.pdf", pdf, "application/pdf"),
    ]).run(timeout=30)
    photo_id, pdf_id = app.session_state["scan_page_order"]

    def outputs():
        data = {}
        for extension in ("pdf", "png", "jpg"):
            app.checkbox(key="export_all").set_value(extension == "pdf").run(timeout=30)
            data[extension] = _prepare(app, extension).data
        return data

    assert not _prepare(app).data
    first = ((45, 60), (340, 60), (340, 260), (45, 260))
    app.session_state["scan_adjustments"] = {photo_id: PhotoAdjustment(first)}
    app.run(timeout=30)
    before = outputs()
    assert before["jpg"].startswith(b"\xff\xd8")

    second = ((90, 65), (360, 65), (360, 290), (90, 290))
    app.session_state["scan_adjustments"] = {photo_id: PhotoAdjustment(second, 1)}
    app.run(timeout=30)
    after = outputs()
    assert before.keys() == after.keys()
    assert all(before[key] != after[key] for key in before)
    app.button(key=f"scan_down_{photo_id}").click().run(timeout=30)
    app.button(key=f"scan_select_{pdf_id}").click().run(timeout=30)
    assert not any(button.key == "scan_download" for button in app.get("download_button"))
    assert app.session_state["scan_page_order"] == [pdf_id, photo_id]
    assert app.session_state["scan_adjustments"] == {photo_id: PhotoAdjustment(second, 1)}
    assert not app.exception
