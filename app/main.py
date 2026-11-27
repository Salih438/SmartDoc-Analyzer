"""SmartDoc uygulama arayüzü; görüntü işleme algoritmaları ``src`` içindedir."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from typing import Any, Literal, get_args, get_type_hints

import cv2
import numpy as np
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.comparison_view import render_comparisons
from app.components.corner_editor import corner_editor
from app.components.image_viewer import display_image
from app.document_tools import capture_warnings, render_document_tools, render_draft
from app.draft import WorkspaceDraft
from app.i18n import t
from app.output import render_export
from app.styles import inject_styles
from app.workspace import PageEntry, PhotoAdjustment, UploadSource, add_split_sources, queue_pages, resolve_page
from src.analysis.histogram import plot_histogram
from src.analysis.image_info import (
    ImageDecodeError, SCAN_IMAGE_EXTENSIONS, get_image_info, load_image_from_bytes,
)
from src.document.detection import DetectionResult
from src.document.perspective import four_point_transform, validate_manual_corners
from src.evaluation.metrics import sharpness_laplacian_var
from src.export.pdf import A4Orientation, images_to_pdf
from src.export.pdf_pages import (
    PDF_EXPORT_EDGE, PdfInputError, count_pdf_pages, render_pdf_page,
)
from src.ocr.engine import check_installation, correct_orientation, is_available, run_ocr
from src.pipeline import PipelineConfig, PipelineResult, process_image, select_ocr_input
from src.preprocessing.grayscale import to_grayscale
from src.preprocessing.illumination import flatten_background
from src.scan import SCAN_MODES, SCAN_PIPELINE_CONFIG, ScanMode, make_scan


TARA_CONFIG = SCAN_PIPELINE_CONFIG
MAX_CACHE_ENTRIES = 8
MAX_SCAN_CACHE_ENTRIES = 32
MAX_PDF_CACHE_ENTRIES = 8
MAX_UPLOAD_PAGES = 8
SCAN_LABELS = {
    "color": "mode_color",
    "gray": "mode_gray",
    "bw": "mode_bw",
    "original": "mode_original",
}
CONFIG_WIDGETS = {
    "cfg_detect", "cfg_strategy", "cfg_canny", "cfg_detect_denoise",
    "cfg_detection_fallback", "cfg_enhance", "cfg_denoise", "cfg_sharpen",
    "cfg_binarize", "cfg_morphology", "cfg_allow_unrectified",
}


@st.cache_data(show_spinner=False, max_entries=MAX_CACHE_ENTRIES)
def _decode_uploaded_image(data: bytes, filename: str) -> np.ndarray:
    """Safely cache image decoding by the uploaded file bytes."""
    return load_image_from_bytes(data, filename=filename)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_pdf_count(_data: bytes, digest: str) -> tuple[int, str | None]:
    try:
        return count_pdf_pages(_data), None
    except PdfInputError as exc:
        return 0, exc.reason


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_pdf_preview(_data: bytes, digest: str, index: int) -> np.ndarray:
    return render_pdf_page(_data, index)


@st.cache_data(show_spinner=False, max_entries=MAX_CACHE_ENTRIES)
def _cached_image_analysis(_image: np.ndarray, image_key: str) -> dict[str, object]:
    """Cache pure image analysis by explicit content identity."""
    del image_key
    information: dict[str, object] = get_image_info(_image)
    information["sharpness"] = sharpness_laplacian_var(to_grayscale(_image))
    return information


@st.cache_data(show_spinner=False, max_entries=MAX_CACHE_ENTRIES)
def _cached_pipeline(
    _image: np.ndarray, image_key: str, config_json: str, retain_intermediates: bool = True
) -> PipelineResult:
    """Cache processing by hash/config; retain diagnostics only for Advanced."""
    del image_key
    config = PipelineConfig(**json.loads(config_json))
    result = process_image(_image.copy(), config)
    if retain_intermediates:
        return result
    compact_detection = replace(result.detection, debug={})
    return replace(
        result,
        original=_image,
        gray=None,
        enhanced=None,
        denoised=None,
        binary=None,
        detection=compact_detection,
        steps=[],
        info_before={},
        info_after={},
    )


@st.cache_data(show_spinner=False, max_entries=MAX_CACHE_ENTRIES)
def _cached_flattened_scan_source(
    _image: np.ndarray, image_key: str
) -> np.ndarray:
    """Cache the costly background estimate using a separate content hash."""
    del image_key
    return flatten_background(_image)


@st.cache_data(show_spinner=False, max_entries=MAX_SCAN_CACHE_ENTRIES)
def _cached_scan(
    _image: np.ndarray, image_key: str, mode: ScanMode, rectified: bool = True,
    turns: int = 0, shadow: bool = True, contrast: int = 100,
) -> np.ndarray:
    """Cache inexpensive scan rendering by source identity and selected mode."""
    source = _image
    if mode != "original" and shadow:
        source = _cached_flattened_scan_source(source, image_key)
    if mode != "original" and contrast != 100:
        gain = contrast / 100
        source = cv2.addWeighted(source, gain, source, 0, 128 * (1 - gain))
    scan = make_scan(
        source, mode, inset_fraction=0.01 if rectified else 0.0,
        background_flattened=mode != "original",
    )
    return np.ascontiguousarray(np.rot90(scan, -turns)) if turns else scan


@st.cache_data(show_spinner=False, max_entries=MAX_CACHE_ENTRIES)
def _cached_manual_warp(_image: np.ndarray, content_key: str, corners: tuple) -> np.ndarray:
    return four_point_transform(_image, np.asarray(corners, dtype=np.float32))[0]


@st.cache_data(show_spinner=False, max_entries=MAX_PDF_CACHE_ENTRIES)
def _cached_pdf(
    _images: list[np.ndarray], batch_key: str, mode: str,
    page_size: str = "a4", a4_orientation: str = "auto",
) -> bytes:
    """PDF'yi sıralı sayfa kimliği, mod ve sayfa ayarlarıyla önbelleğe alır."""
    del batch_key, mode
    output = BytesIO()
    images_to_pdf(
        _images, output, page_size=page_size, dpi=300,
        a4_orientation=a4_orientation,
    )
    return output.getvalue()


def _literal_options(field: str) -> tuple[str, ...]:
    """Read valid options from PipelineConfig Literal annotations."""
    choices = get_args(get_type_hints(PipelineConfig)[field])
    if not choices or not all(isinstance(choice, str) for choice in choices):
        raise TypeError(f"PipelineConfig.{field} alanında seçenek tanımı bulunamadı.")
    return tuple(choices)


def _option_label(field: str, value: str) -> str:
    """Translate internal option values into concise user-facing labels."""
    key = f"{field}_{value}"
    try:
        return t(key)
    except KeyError:
        return value


def _safe_download_stem(filename: str) -> str:
    """Keep Unicode basename characters while removing unsafe name characters."""
    cleaned = re.sub(r"[\\/<>:\"|?*\x00-\x1f]", "_", Path(filename).stem).strip(" .")
    return cleaned or "smartdoc"


def _make_config() -> PipelineConfig:
    """Build the Advanced-only configuration from its sidebar controls."""
    with st.sidebar:
        st.caption(t("advanced_only"))
        if st.button(t("reset"), key="cfg_reset"):
            for widget_key in CONFIG_WIDGETS:
                st.session_state.pop(widget_key, None)
            st.rerun()
        st.subheader(t("settings"))
        defaults = PipelineConfig()
        detect = st.checkbox(t("detect"), value=defaults.detect, key="cfg_detect")
        strategy = st.selectbox(
            t("strategy"), _literal_options("detection_strategy"),
            index=_literal_options("detection_strategy").index(defaults.detection_strategy),
            key="cfg_strategy", format_func=lambda value: _option_label("detection_strategy", value),
        )
        canny_mode = st.selectbox(
            t("canny"), _literal_options("canny_mode"),
            index=_literal_options("canny_mode").index(defaults.canny_mode), key="cfg_canny",
            format_func=lambda value: _option_label("canny_mode", value),
        )
        detect_denoise = st.checkbox(
            t("detect_denoise"), value=defaults.detect_denoise, key="cfg_detect_denoise"
        )
        detection_fallback = st.checkbox(
            t("fallback"), value=defaults.detection_fallback, key="cfg_detection_fallback"
        )
        enhance = st.selectbox(
            t("enhance"), _literal_options("enhance"),
            index=_literal_options("enhance").index(defaults.enhance), key="cfg_enhance",
            format_func=lambda value: _option_label("enhance", value),
        )
        denoise = st.selectbox(
            t("denoise"), _literal_options("denoise"),
            index=_literal_options("denoise").index(defaults.denoise), key="cfg_denoise",
            format_func=lambda value: _option_label("denoise", value),
        )
        sharpen = st.selectbox(
            t("sharpen"), _literal_options("sharpen"),
            index=_literal_options("sharpen").index(defaults.sharpen), key="cfg_sharpen",
            format_func=lambda value: _option_label("sharpen", value),
        )
        binarize = st.selectbox(
            t("binarize"), _literal_options("binarize"),
            index=_literal_options("binarize").index(defaults.binarize), key="cfg_binarize",
            format_func=lambda value: _option_label("binarize", value),
        )
        morphology = st.selectbox(
            t("morphology"), _literal_options("morphology"),
            index=_literal_options("morphology").index(defaults.morphology), key="cfg_morphology",
            format_func=lambda value: _option_label("morphology", value),
        )
        allow_unrectified = st.checkbox(
            t("allow_unrectified"), value=defaults.allow_unrectified,
            key="cfg_allow_unrectified",
        )
    return PipelineConfig(
        detect=detect,
        detection_strategy=strategy,
        canny_mode=canny_mode,
        detect_denoise=detect_denoise,
        detection_fallback=detection_fallback,
        enhance=enhance,
        denoise=denoise,
        sharpen=sharpen,
        binarize=binarize,
        morphology=morphology,
        allow_unrectified=allow_unrectified,
    )


def _detection_overlay(image: np.ndarray, detection: DetectionResult) -> np.ndarray:
    """Duruma göre belge sınırını kopya görüntü üzerine çizer."""
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
    if detection.status in {"ok", "low_confidence"} and detection.corners is not None:
        color = (0, 180, 90) if detection.status == "ok" else (0, 180, 255)
        cv2.polylines(overlay, [np.rint(detection.corners).astype(np.int32)], True, color, 3)
    return overlay


def _natural_sort_key(value: str) -> tuple[tuple[int, object], ...]:
    """Dosya adlarını doğal sıralar; ör. sayfa2, sayfa10'dan önce gelir."""
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", value)
    )


def _load_sources(uploads: list[UploadedFile]) -> dict[str, UploadSource]:
    totals = Counter(item.name.casefold() for item in uploads)
    seen: Counter[str] = Counter()
    sources = {}
    previous = st.session_state.get("upload_digests", {})
    digests = {}
    for item in sorted(uploads, key=lambda upload: _natural_sort_key(upload.name)):
        file_name = item.name.casefold()
        seen[file_name] += 1
        label = t("scan_duplicate", name=item.name, number=seen[file_name]) if totals[file_name] > 1 else item.name
        data = item.getvalue()
        digest = previous.get(item.file_id) or hashlib.sha256(data).hexdigest()
        digests[item.file_id] = digest
        is_pdf = Path(item.name).suffix.casefold() == ".pdf"
        page_count, issue = _cached_pdf_count(data, digest) if is_pdf else (1, None)
        sources[f"{item.file_id}_{digest}"] = UploadSource(
            item.name, label, data, digest, page_count, is_pdf, issue,
        )
    st.session_state["upload_digests"] = digests
    return sources


def _source_preview(entry: PageEntry) -> np.ndarray:
    source = entry.source
    if source.is_pdf:
        return _cached_pdf_preview(source.data, source.digest, entry.index)
    return _decode_uploaded_image(source.data, source.filename)


def _page_stem(entry: PageEntry) -> str:
    stem = _safe_download_stem(entry.source.filename)
    if entry.source.segment is not None:
        return f"{stem}_belge-{entry.source.segment:02d}"
    return f"{stem}_sayfa-{entry.index + 1:02d}" if entry.source.is_pdf else stem


def _encode_image(image: np.ndarray, extension: Literal["png", "jpg"] = "png") -> bytes:
    """Encode one BGR or grayscale image with its requested file format."""
    parameters = [cv2.IMWRITE_JPEG_QUALITY, 95] if extension == "jpg" else []
    success, buffer = cv2.imencode(f".{extension}", image, parameters)
    if not success:
        raise ValueError(t("scan_raster_error"))
    return buffer.tobytes()


def _show_error(message: str, exc: Exception, key: str) -> None:
    """Show a concise localized error and keep technical details collapsed."""
    st.error(message)
    with st.expander(t("details"), key=key):
        st.code(str(exc))


def _render_result(
    result: PipelineResult, config: PipelineConfig, source_stem: str, key_prefix: str
) -> None:
    """Render processing output and uniquely keyed downloads."""
    st.write({t("detection"): result.detection.status, t("rectified"): result.rectified})
    for warning in result.warnings:
        st.warning(warning)
    if config.detect and not result.rectified and result.detection.status != "ok":
        st.info(t("warning_no_rectification"))
        return
    original_column, rectified_column = st.columns(2)
    with original_column:
        display_image(st, result.original, t("original"), max_dimension=1400)
    with rectified_column:
        if result.rectified and result.gray is not None:
            display_image(st, result.gray, t("rectified_gray"))
        elif result.gray is not None:
            display_image(st, result.gray, t("unrectified_gray"))
    for key, image in (("enhanced", result.enhanced), ("denoised", result.denoised), ("binary_output", result.binary)):
        if image is not None:
            display_image(st, image, t(key))
    st.subheader(t("steps"))
    st.dataframe(result.steps, width="stretch")
    st.subheader(t("before_after"))
    st.dataframe(
        [{t("stage"): t("stage_before"), **result.info_before}, {t("stage"): t("stage_after"), **result.info_after}],
        width="stretch",
    )
    if result.binary is not None:
        st.download_button(
            t("advanced_png_download"), data=_encode_image(result.binary),
            file_name=f"{source_stem}_sonuc.png", mime="image/png",
            key=f"{key_prefix}_result_png",
        )
    metadata = {"config": asdict(config), "steps": result.steps, "warnings": result.warnings}
    st.download_button(
        t("advanced_json_download"),
        data=json.dumps(metadata, ensure_ascii=False, indent=2),
        file_name=f"{source_stem}_pipeline.json", mime="application/json",
        key=f"{key_prefix}_result_json",
    )


def _render_empty_advanced(tabs: list[Any]) -> None:
    """Show localized empty states in each Advanced section."""
    for tab, key in zip(tabs, ("empty_analysis", "empty_detection", "empty_processing", "empty_comparison", "empty_export", "empty_ocr")):
        with tab:
            st.info(t(key))


def _render_advanced(entry: PageEntry | None) -> None:
    """Use the current workspace page for analysis and OCR."""
    config = _make_config()
    advanced = st.tabs(tuple(t(key) for key in ("analysis", "detection", "processing", "comparison", "export", "ocr")))
    if entry is None:
        _render_empty_advanced(advanced)
        return

    source = entry.source
    try:
        image = _source_preview(entry)
    except (ImageDecodeError, PdfInputError) as exc:
        reason = exc.reason if source.is_pdf else f"upload_{exc.reason}"
        st.error(t("upload_error", filename=entry.label, detail=t(reason)))
        _render_empty_advanced(advanced)
        return
    if source.is_pdf:
        config = replace(config, detect=False, detection_fallback=False, allow_unrectified=True)
    image_key = entry.content_key
    source_stem = _page_stem(entry)
    config_key = json.dumps(asdict(config), sort_keys=True)
    try:
        result = _cached_pipeline(image, image_key, config_key)
    except (TypeError, ValueError, cv2.error) as exc:
        _show_error(t("pipeline_error"), exc, "advanced_pipeline_error")
        return
    with advanced[0]:
        st.subheader(t("image_summary"))
        analysis_image, analysis_key = image, image_key
        if entry.source.is_pdf:
            st.caption("Analiz kaynağı · PDF sayfasının önizlemesi")
        elif st.radio("Ölçülecek görüntü", ("Orijinal fotoğraf", "Tarama sonucu"),
                      horizontal=True, key="analysis_source") == "Tarama sonucu":
            key = st.session_state["scan_selected_page"]
            adjustment = st.session_state["scan_adjustments"].get(key, PhotoAdjustment())
            page = _process_scan_page(entry, json.dumps(asdict(TARA_CONFIG), sort_keys=True),
                                      adjustment.mode, key in st.session_state["scan_consented_pages"], adjustment)
            analysis_image, analysis_key = page.scan, page.scan_key
        if analysis_image is not None:
            info = _cached_image_analysis(analysis_image, analysis_key)
            brightness, contrast = st.columns(2)
            brightness.metric("Ortalama parlaklık", f"{info['mean_brightness']:.1f} / 255")
            contrast.metric("Kontrast (standart sapma)", f"{info['std_contrast']:.1f}")
            display_image(st, analysis_image, entry.label)
            st.dataframe([info], width="stretch")
            figure, _ = plot_histogram(to_grayscale(analysis_image))
            st.pyplot(figure, clear_figure=True)
            figure.clear()
        else:
            st.info("Bu sayfanın taramasını Tara ekranında onaylayın veya köşelerini düzeltin.")

    with advanced[1]:
        if source.is_pdf:
            st.info(t("advanced_pdf_detection"))
        else:
            detection = result.detection
            status_label = {"ok": t("status_ok"), "low_confidence": t("status_low"), "not_found": t("status_missing")}.get(detection.status, t("status_missing"))
            st.write({t("status"): status_label, t("score"): round(detection.score, 4)})
            with st.expander(t("details"), key="advanced_detection_details"):
                st.write({t("detail_reason"): detection.reason})
            display_image(st, _detection_overlay(image, detection), t("detection_overlay"))
            columns = st.columns(2)
            for column, debug_key, label in zip(columns, ("edges", "mask"), ("edge_map", "mask")):
                with column:
                    value = detection.debug.get(debug_key)
                    if isinstance(value, np.ndarray):
                        display_image(st, value, t(label))
            candidates = detection.debug.get("candidates", [])
            st.caption(f"{t('candidate_count')}: {len(candidates) if hasattr(candidates, '__len__') else 0}")
            if detection.status != "ok":
                st.warning(t("low_help"))

    with advanced[2]:
        st.caption(t("advanced_auto_note"))
        _render_result(result, config, source_stem, "processing")

    with advanced[3]:
        if st.button(t("run_comparisons"), key="run_comparisons"):
            try:
                render_comparisons(st, to_grayscale(image))
            except (TypeError, ValueError, cv2.error) as exc:
                _show_error(t("comparison_error"), exc, "comparison_error_details")
        else:
            st.info(t("comparison_prompt"))

    with advanced[4]:
        _render_result(result, config, source_stem, "export")

    with advanced[5]:
        if not is_available():
            st.info(t("tesseract_missing"))
        else:
            source = st.selectbox(
                t("ocr_source"), _literal_options("ocr_source"), key="ocr_source",
                format_func=lambda value: _option_label("ocr_source", value),
            )
            languages = check_installation().get("missing", [])
            if languages:
                st.warning(t("missing_languages"))
            language = st.selectbox(
                t("ocr_lang"), ("tur+eng", "tur", "eng"), key="ocr_lang",
                format_func=lambda value: t(f"language_{value.replace('+', '_')}") ,
            )
            orient = st.checkbox(t("orientation"), value=True, key="ocr_orient")
            if st.button(t("run_ocr"), key="run_ocr"):
                try:
                    ocr_image, actual_source = select_ocr_input(result, replace(config, ocr_source=source))
                    if ocr_image is None:
                        st.warning(t("no_binary"))
                    else:
                        if actual_source != source:
                            st.info(t("fallback_ocr"))
                        orientation_warning = None
                        if orient:
                            ocr_image, orientation_warning = correct_orientation(ocr_image, lang=language)
                        ocr_result = run_ocr(ocr_image, lang=language)
                        st.session_state["ocr_result"] = ocr_result
                        st.session_state["ocr_result_key"] = (image_key, config_key, source, language, orient)
                        st.session_state["ocr_warning"] = orientation_warning
                except (RuntimeError, TypeError, ValueError, cv2.error) as exc:
                    _show_error(t("ocr_error"), exc, "ocr_error_details")
            ocr_result = st.session_state.get("ocr_result")
            expected_ocr_key = (image_key, config_key, source, language, orient)
            if ocr_result is not None and st.session_state.get("ocr_result_key") == expected_ocr_key:
                if st.session_state.get("ocr_warning"):
                    st.warning(st.session_state["ocr_warning"])
                st.metric(t("ocr_confidence"), f"{ocr_result.mean_conf:.1f}")
                st.text_area(t("ocr_text"), value=ocr_result.text, height=220, key="ocr_text")
                st.download_button(
                    t("advanced_txt_download"), data=ocr_result.text.encode("utf-8"),
                    file_name=f"{source_stem}_ocr.txt", mime="text/plain; charset=utf-8",
                    key="ocr_text_download",
                )


@dataclass
class ScanPage:
    entry: PageEntry
    adjustment: PhotoAdjustment = PhotoAdjustment()
    image: np.ndarray | None = None
    result: PipelineResult | None = None
    scan: np.ndarray | None = None
    scan_key: str | None = None
    issue: str | None = None

    def status(self) -> str:
        if self.issue:
            return "Okunamadı"
        if self.ready:
            return "Hazır"
        return "Düzeltme gerekiyor"

    @property
    def ready(self) -> bool:
        return self.entry.source.is_pdf or self.scan is not None


def _process_scan_page(
    entry: PageEntry, config_json: str, mode: ScanMode, allow_unrectified: bool,
    adjustment: PhotoAdjustment = PhotoAdjustment(),
) -> ScanPage:
    page = ScanPage(entry, adjustment)
    if entry.source.is_pdf:
        return page

    try:
        page.image = _source_preview(entry)
    except ImageDecodeError as exc:
        page.issue = t(f"upload_{exc.reason}")
        return page

    corners = adjustment.corners or entry.source.segment_corners
    if entry.source.segment_corners is None:
        try:
            page.result = _cached_pipeline(page.image, entry.content_key, config_json, retain_intermediates=False)
        except (TypeError, ValueError, cv2.error):
            if corners is None and not (allow_unrectified or adjustment.full_frame):
                page.issue = t("scan_page_error")
                return page
    try:
        rectified = page.result.rectified_image if page.result is not None else None
        if adjustment.full_frame:
            rectified = None
        kind = "automatic" if rectified is not None else "full"
        if corners is not None:
            rectified = _cached_manual_warp(page.image, entry.content_key, corners)
            kind = "manual"
        if rectified is not None or allow_unrectified or adjustment.full_frame:
            source = rectified if rectified is not None else page.image
            geometry_key = json.dumps((entry.content_key, kind, corners), separators=(",", ":"))
            page.scan = _cached_scan(source, geometry_key, mode, rectified is not None,
                                     adjustment.turns, adjustment.shadow, adjustment.contrast)
            page.scan_key = json.dumps((geometry_key, mode, adjustment.turns, adjustment.shadow, adjustment.contrast))
    except (TypeError, ValueError, cv2.error):
        page.issue = t("scan_page_error")
    return page


def _render_page_list(entries, selected, excluded, removed, statuses, issues) -> None:
    order = list(entries)
    with st.container(key="scan_page_list", gap="small"):
        for index, (page_id, entry) in enumerate(entries.items()):
            is_selected = page_id == selected
            with st.container(key=f"scan_card_{'selected' if is_selected else 'idle'}_{page_id}",
                              border=True, gap="xsmall"):
                st.text(t("scan_page_name", index=index + 1, filename=entry.label))
                status = statuses.get(page_id, "İncelenmedi")
                if page_id in issues:
                    st.error("Okunamadı · " + t("upload_error", filename=entry.label, detail=issues[page_id]))
                else:
                    st.caption("Hazır · PDF" if entry.source.is_pdf else status)
                if not is_selected:
                    if st.button(t("select_page"), key=f"scan_select_{page_id}", width="stretch"):
                        st.session_state["scan_selected_page"] = page_id
                        st.rerun()
                    continue
                st.caption(t("scan_selected"))
                with st.container(horizontal=True, gap="xsmall"):
                    if st.button(
                        t("move_up"), icon=":material/arrow_upward:",
                        key=f"scan_up_{page_id}", disabled=index == 0, wrap=True,
                    ):
                        order[index - 1], order[index] = order[index], order[index - 1]
                        st.session_state["scan_page_order"] = order
                        st.rerun()
                    if st.button(
                        t("move_down"), icon=":material/arrow_downward:",
                        key=f"scan_down_{page_id}", disabled=index == len(order) - 1, wrap=True,
                    ):
                        order[index], order[index + 1] = order[index + 1], order[index]
                        st.session_state["scan_page_order"] = order
                        st.rerun()
                    if st.button(t("remove_page"), icon=":material/delete:", key=f"scan_remove_{page_id}", wrap=True):
                        excluded.add(page_id)
                        st.rerun()
    if removed:
        with st.expander(t("scan_removed", count=len(removed)), expanded=not entries):
            if len(order) == MAX_UPLOAD_PAGES:
                st.caption(f"Geri eklerken yer açmak için {entries[order[-1]].label} bekleme listesine geçer.")
            for page_id, name in removed.items():
                if st.button(t("scan_restore", filename=name), key=f"scan_restore_{page_id}", width="stretch"):
                    excluded.remove(page_id)
                    st.session_state["scan_page_order"] = [*order[:MAX_UPLOAD_PAGES - 1], page_id]
                    st.session_state["scan_selected_page"] = page_id
                    st.rerun()


def _save_adjustment(page_id, adjustment):
    current = st.session_state["scan_adjustments"]
    previous = current.get(page_id, PhotoAdjustment())
    if previous != adjustment:
        st.session_state["scan_undo"][page_id] = previous
        current[page_id] = adjustment


def _photo_settings(page_id, adjustment):
    labels = [t(SCAN_LABELS[mode]) for mode in SCAN_MODES]

    def changed():
        label = st.session_state["scan_mode"]
        mode = SCAN_MODES[labels.index(label)] if label in labels else adjustment.mode
        _save_adjustment(page_id, replace(adjustment, mode=mode, shadow=st.session_state["edit_shadow"],
                                          contrast=st.session_state["edit_contrast"]))

    st.session_state["scan_mode"] = t(SCAN_LABELS[adjustment.mode])
    st.session_state["edit_shadow"] = adjustment.shadow
    st.session_state["edit_contrast"] = adjustment.contrast
    st.segmented_control(t("scan_photo_mode"), labels, key="scan_mode", wrap=True, on_change=changed)
    with st.expander("Işık ve kontrast"):
        st.checkbox("Gölgeyi azalt", key="edit_shadow", on_change=changed, disabled=adjustment.mode == "original")
        st.slider("Kontrast (%)", 60, 160, step=5, key="edit_contrast", on_change=changed,
                  disabled=adjustment.mode == "original")


def _batch_settings(entries, adjustments, issues):
    photos = [key for key, entry in entries.items() if not entry.source.is_pdf and key not in issues]
    if len(photos) < 2:
        return
    with st.expander("Toplu düzenle"):
        picked = st.pills("Fotoğraf sayfaları", photos, key="batch_pages", selection_mode="multi",
                          format_func=lambda key: entries[key].label)
        mode = st.segmented_control("Ortak tarama modu", SCAN_MODES[:3], default="color", key="batch_mode",
                                    format_func=lambda value: t(SCAN_LABELS[value]), wrap=True)
        if st.button("Seçili sayfalara uygula", key="apply_batch", disabled=not picked or not mode):
            for key in picked:
                _save_adjustment(key, replace(adjustments.get(key, PhotoAdjustment()), mode=mode))
            st.session_state["batch_notice"] = f"{t(SCAN_LABELS[mode])} uygulandı · " + ", ".join(entries[key].label for key in picked)
            st.rerun()
        if notice := st.session_state.pop("batch_notice", None):
            st.success(notice)


def _render_corner_controls(
    page_id: str, page: ScanPage, adjustments: dict[str, PhotoAdjustment],
) -> bool:
    if st.session_state.get("scan_edit_page") == page_id:
        st.caption(t("corner_help"))
        automatic = page.entry.source.segment_corners
        if automatic is None and page.result is not None and page.result.detection.corners is not None:
            automatic = tuple(map(tuple, page.result.detection.corners.tolist()))
        corners = page.adjustment.corners
        if corners is None and automatic is not None:
            corners = automatic
        action = corner_editor(
            page.image, page.entry.content_key, list(corners or ()), automatic is not None,
            key=f"scan_corner_editor_{page_id}",
        )
        if not action:
            return True
        action_type = action.get("type")
        if action_type == "apply":
            try:
                corners = validate_manual_corners(action.get("points"), page.image.shape)
            except ValueError as exc:
                st.error(str(exc))
                return True
            _save_adjustment(page_id, replace(page.adjustment, corners=tuple(map(tuple, corners.tolist())), full_frame=False))
        elif action_type == "automatic" and automatic is not None:
            _save_adjustment(page_id, replace(page.adjustment, corners=None, full_frame=False))
        elif action_type != "cancel":
            return True
        st.session_state.pop("scan_edit_page", None)
        st.rerun()

    with st.container(horizontal=True, gap="xsmall"):
        if st.button(t("corner_edit"), key=f"scan_edit_{page_id}", icon=":material/crop:", wrap=True):
            st.session_state["scan_edit_page"] = page_id
            st.rerun()
        if page.scan is not None and st.button(
            t("scan_rotate"), key=f"scan_rotate_{page_id}", icon=":material/rotate_right:", wrap=True,
        ):
            _save_adjustment(page_id, replace(page.adjustment, turns=(page.adjustment.turns + 1) % 4))
            st.rerun()
        if st.button("Orijinale dön", key="restore_original", wrap=True):
            _save_adjustment(page_id, PhotoAdjustment(mode="original", full_frame=page.entry.source.segment is None))
            st.rerun()
        if st.button("Geri al", key="undo_edit", disabled=page_id not in st.session_state["scan_undo"], wrap=True):
            adjustments[page_id] = st.session_state["scan_undo"].pop(page_id)
            st.rerun()
    return False


def _render_scan_preview(
    page_id: str, page: ScanPage, view: str,
    adjustments: dict[str, PhotoAdjustment],
) -> None:
    zoom = st.toggle("Yakınlaştır", key="preview_zoom")
    preview_key = "scan_preview_zoom" if zoom else "scan_preview"
    size = 1600 if zoom else 900
    if page.entry.source.is_pdf:
        try:
            image = _source_preview(page.entry)
        except PdfInputError as exc:
            st.error(t("upload_error", filename=page.entry.label, detail=t(exc.reason)))
        else:
            with st.container(key=preview_key, border=True, horizontal_alignment="center"):
                display_image(st, image, page.entry.label, max_dimension=size, width="content")
        return

    if page.image is None:
        st.info(t("scan_pick_readable"))
        return

    if _render_corner_controls(page_id, page, adjustments):
        return
    if page.scan is not None:
        if page.adjustment.corners is not None:
            st.caption(t("scan_manual_active"))
        elif not page.adjustment.full_frame and page.result is not None and page.result.rectified:
            st.caption(t("scan_automatic_active"))
        else:
            st.caption(t("scan_full_active"))
        if page.adjustment.turns:
            st.caption(t("scan_turns_active", degrees=90 * page.adjustment.turns))

    photo = page.image
    if view != "scan_final" or page.scan is None:
        corners = page.adjustment.corners or page.entry.source.segment_corners
        if corners is not None:
            photo = photo.copy()
            outline = np.rint(np.asarray(corners)).astype(np.int32)
            cv2.polylines(photo, [outline], True, (229, 70, 79), 3)
        elif page.result is not None:
            photo = _detection_overlay(page.image, page.result.detection)
    with st.container(key=preview_key, border=True, horizontal_alignment="center"):
        if page.scan is None:
            display_image(st, photo, t("scan_source"), max_dimension=size, width="content")
        elif view == "scan_compare":
            left, right = st.columns(2, gap="small")
            with left:
                display_image(st, photo, t("scan_source"), max_dimension=size, width="content")
            with right:
                display_image(st, page.scan, t("scan_final"), max_dimension=size, width="content")
        elif view == "scan_source":
            display_image(st, photo, t("scan_source"), max_dimension=size, width="content")
        else:
            display_image(st, page.scan, t("scan_final"), max_dimension=size, width="content")

    if page.scan is None and page.issue is None:
        st.warning(t("scan_needs_review", filename=page.entry.label))
        if st.button(t("approve_page"), key=f"scan_approve_{page_id}", width="stretch"):
            _save_adjustment(page_id, replace(page.adjustment, full_frame=True))
            st.rerun()
    if page.adjustment.corners is not None and page.scan is not None:
        st.download_button(
            t("corner_download"), data=json.dumps({"corners": page.adjustment.corners}, indent=2),
            file_name=f"{_page_stem(page.entry)}.manual.corners.json", mime="application/json",
            key=f"scan_manual_json_{page_id}", on_click="ignore",
        )



@st.cache_data(show_spinner=False, max_entries=16)
def _cached_raster_export(
    _entry: PageEntry, content_key: str, extension: Literal["png", "jpg"],
    _scan: np.ndarray | None = None,
) -> bytes:
    source = _entry.source
    if _scan is not None:
        image = _scan
    elif source.is_pdf:
        image = render_pdf_page(source.data, _entry.index, max_edge=PDF_EXPORT_EDGE)
    else:
        image = _source_preview(_entry)
        if source.segment_corners is not None:
            image = _cached_manual_warp(image, content_key, source.segment_corners)
    return _encode_image(image, extension)


@st.cache_data(show_spinner=False, max_entries=32)
def _photo_read_error(_data: bytes, digest: str, filename: str) -> str | None:
    try:
        _decode_uploaded_image(_data, filename)
    except ImageDecodeError as exc:
        return t(f"upload_{exc.reason}")
    return None


def _render_scan(entries, selected, excluded, removed, consented, overflow, source_errors, adjustments) -> None:
    if not entries and not removed:
        return
    statuses = st.session_state.setdefault("page_status", {})
    issues = {}
    for key, entry in entries.items():
        if not entry.source.is_pdf:
            reason = _photo_read_error(entry.source.data, entry.source.digest, entry.source.filename)
            if reason:
                issues[key] = reason
    config_json = json.dumps(asdict(TARA_CONFIG), sort_keys=True)
    current_pages = {}

    def get_scan(key):
        if key in current_pages:
            return current_pages[key]
        adjustment = adjustments.get(key, PhotoAdjustment())
        page = _process_scan_page(entries[key], config_json, adjustment.mode, key in consented, adjustment)
        if key == selected:
            current_pages[key] = page
        statuses[key] = page.status()
        return page

    left, right = st.container(key="scan_layout").columns([1, 2.35], gap="medium")
    with right, st.container(key="scan_workspace", border=True, gap="small"):
        if selected:
            entry = entries[selected]
            st.subheader(t("scan_preview_title"))
            st.text(t("scan_page_of", index=list(entries).index(selected) + 1, total=len(entries), filename=entry.label))
            page = get_scan(selected)
            view = "scan_final"
            if not entry.source.is_pdf and page.image is not None:
                view = st.segmented_control(t("scan_preview_type"), ("scan_final", "scan_source", "scan_compare"),
                                            default="scan_final", format_func=t, key="scan_preview_type",
                                            label_visibility="collapsed", wrap=True) or "scan_final"
            _render_scan_preview(selected, page, view, adjustments)
            if not entry.source.is_pdf and page.image is not None and st.session_state.get("scan_edit_page") != selected:
                corners = page.adjustment.corners or entry.source.segment_corners
                if corners is None and page.result is not None and page.result.detection.corners is not None:
                    corners = tuple(map(tuple, page.result.detection.corners.tolist()))
                warnings = capture_warnings(page.image, entry.content_key, corners)
                if warnings:
                    with st.expander("Çekim kalitesi · kontrol edin"):
                        for warning in warnings:
                            st.write(warning)
                _photo_settings(selected, page.adjustment)
            _batch_settings(entries, adjustments, issues)
            render_document_tools(entries, selected, page, get_scan, _source_preview,
                                  adjustments, excluded, consented)
        else:
            st.info(t("scan_all_removed"))
    if selected:
        with st.container(key="scan_export", border=True):
            reasons = list(source_errors)
            if overflow:
                reasons.append(t("scan_over_limit", count=MAX_UPLOAD_PAGES, names=", ".join(overflow)))
            if removed:
                reasons.append("Listeden çıkarıldı · " + ", ".join(removed.values()))
            render_export(entries, selected, adjustments, consented, issues, reasons, get_scan,
                          _cached_raster_export, _page_stem)
    with left, st.container(key="scan_pages"):
        mobile = "mobile" in st.context.headers.get("User-Agent", "").lower()
        with st.expander(f"Sayfalar ({len(entries)})", expanded=not mobile, key="page_drawer"):
            _render_page_list(entries, selected, excluded, removed, statuses, issues)
        if overflow:
            st.warning(t("scan_over_limit", count=MAX_UPLOAD_PAGES, names=", ".join(overflow)))


def _render_workspace(uploads: list[UploadedFile], is_scan: bool) -> None:
    originals = _load_sources(uploads)
    if st.session_state.get("demo_active"):
        sample = ROOT / "examples" / "atolye-listesi.jpg"
        data = sample.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        originals["demo_" + digest] = UploadSource(sample.name, "Örnek · Atölye listesi", data, digest)
    splits = st.session_state.setdefault("document_splits", {})
    for key in list(splits):
        if key not in originals:
            del splits[key]
    sources = add_split_sources(originals, splits)
    invalid = [source for source in sources.values() if source.issue]
    for source in invalid:
        st.error(t("upload_error", filename=source.label, detail=t(source.issue)))

    excluded: set[str] = st.session_state.setdefault("scan_excluded_pages", set())
    consented: set[str] = st.session_state.setdefault("scan_consented_pages", set())
    adjustments: dict[str, PhotoAdjustment] = st.session_state.setdefault("scan_adjustments", {})
    undo = st.session_state.setdefault("scan_undo", {})
    statuses = st.session_state.setdefault("page_status", {})
    for mapping in (undo, statuses):
        for key in list(mapping):
            if resolve_page(key, sources) is None:
                del mapping[key]
    removed = {}
    for page_id in tuple(excluded):
        entry = resolve_page(page_id, sources)
        if entry is None:
            excluded.discard(page_id)
        else:
            removed[page_id] = entry.label
    consented.intersection_update(key for key in tuple(consented) if resolve_page(key, sources) is not None)
    for page_id in tuple(adjustments):
        if resolve_page(page_id, sources) is None:
            del adjustments[page_id]
    pages, overflow = queue_pages(sources, st.session_state.get("scan_page_order", []), excluded, MAX_UPLOAD_PAGES)
    st.session_state["scan_page_order"] = list(pages)
    selected = st.session_state.get("scan_selected_page")
    if selected not in pages:
        selected = next(iter(pages), "")
        st.session_state["scan_selected_page"] = selected
    if not is_scan or st.session_state.get("scan_edit_page") != selected:
        st.session_state.pop("scan_edit_page", None)

    if not pages:
        for key in ("prepared_output", "export_signature", "export_selection"):
            st.session_state.pop(key, None)
    if is_scan:
        _render_scan(pages, selected, excluded, removed, consented, overflow, [f"{source.label} — {t(source.issue)}" for source in invalid], adjustments)
        render_draft(originals, WorkspaceDraft(list(pages), selected, excluded, consented, adjustments, splits))
    else:
        # Keep export controls and the preview style through Streamlit's widget cleanup.
        for key in ("output_format", "export_all", "scan_a4_orientation", "scan_raster_photo_source",
                    "scan_pdf_quality", "scan_searchable_pdf", "scan_pdf_ocr_language",
                    "scan_preview_type", "preview_zoom"):
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        if pages:
            selected = st.selectbox(
                t("advanced_selected_page"), list(pages), index=list(pages).index(selected),
                format_func=lambda key: pages[key].label, key="advanced_page",
            )
            st.session_state["scan_selected_page"] = selected
        _render_advanced(pages.get(selected))


def main() -> None:
    """Render the shared Scan and Advanced workspace."""
    st.set_page_config(
        page_title=t("brand"), page_icon=":material/document_scanner:", layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    with st.container(key="scan_header", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(t("brand"), width="content")
        view = st.segmented_control(
            t("workspace"), (t("scan"), t("advanced")),
            default=t("scan"), key="main_view", label_visibility="collapsed", wrap=True,
        )
    is_scan = view != t("advanced")
    demo_active = st.session_state.get("demo_active", False)
    has_upload = bool(st.session_state.get("document_upload")) or demo_active
    upload_area = st.expander("Dosya ekle", key="add_more", expanded=False) if has_upload else st.container(border=True)
    with upload_area, st.container(key="scan_upload", gap="small"):
        if not has_upload:
            st.subheader("Dosya ekle")
        st.caption(t("workspace_upload_limit", count=MAX_UPLOAD_PAGES, megabytes=st.get_option("server.maxUploadSize")))
        uploaded_files = st.file_uploader(
            t("workspace_upload"), type=("pdf", *(suffix[1:] for suffix in SCAN_IMAGE_EXTENSIONS)),
            accept_multiple_files=True, label_visibility="collapsed", key="document_upload",
        ) or []
        if uploaded_files:
            st.caption(t("workspace_file_count", count=len(uploaded_files)))
        if demo_active:
            if st.button("Örnek belgeyi kaldır", key="remove_demo"):
                st.session_state["demo_active"] = False
                st.rerun()
        elif not uploaded_files and is_scan:
            if st.button("Örnek belgeyi dene", key="try_demo", icon=":material/document_scanner:"):
                st.session_state["demo_active"] = True
                st.session_state["scan_preview_type"] = "scan_compare"
                st.rerun()
    _render_workspace(uploaded_files, is_scan)


if __name__ == "__main__":
    main()
