"""Prepare a snapshot of the ordered output only on an explicit request."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile

import cv2
import streamlit as st

from app.i18n import t
from app.workspace import PageEntry
from src.export.pdf import images_to_pdf, photo_canvas
from src.export.pdf_pages import PdfInputError, PdfPageReference, merge_pdf_pages
from src.ocr.engine import searchable_pdf_page


PDF_PRESETS = {
    "Yüksek kalite": (300, 95),
    "Dengeli": (210, 84),
    "Küçük dosya": (150, 72),
}


@dataclass
class PreparedOutput:
    data: bytes | None
    filename: str
    mime: str
    included: list[str]
    omitted: list[str]
    notes: list[str]


def prepare_output(entries, picked, extension, orientation, photo_source,
                   get_scan, get_raster, page_stem, issues, *,
                   pdf_settings: tuple[int, int] = (300, 95), ocr_language: str | None = None):
    dpi, jpeg_quality = pdf_settings
    native_or_images = []
    rasters = []
    included = []
    omitted = []
    notes = []
    for page_id in picked:
        entry = entries[page_id]
        try:
            if page_id in issues:
                raise ValueError(issues[page_id])
            scan = None
            pixels_key = entry.content_key
            if not entry.source.is_pdf and (extension == "pdf" or photo_source == "scan"):
                page = get_scan(page_id)
                if page.issue:
                    raise ValueError(page.issue)
                if page.scan is None and extension == "pdf":
                    raise ValueError("Köşeleri düzeltin veya tüm fotoğrafı kullanmayı onaylayın.")
                scan = page.scan
                if scan is not None:
                    pixels_key = page.scan_key
            if extension == "pdf":
                if entry.source.is_pdf:
                    native_or_images.append(PdfPageReference(entry.source.data, entry.index))
                elif ocr_language:
                    data = searchable_pdf_page(photo_canvas(scan, dpi, orientation), dpi, ocr_language)
                    native_or_images.append(PdfPageReference(data, 0))
                else:
                    native_or_images.append(scan)
            else:
                rasters.append(get_raster(entry, pixels_key, extension, scan))
                if photo_source == "scan" and not entry.source.is_pdf and scan is None:
                    notes.append(f"{entry.label} · Tarama onaylanmadığı için kaynak fotoğraf kullanıldı.")
            included.append(page_id)
        except PdfInputError as exc:
            omitted.append(f"{entry.label} — {t(exc.reason)}")
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            omitted.append(f"{entry.label} — {exc}")
    data = None
    mime = "application/pdf"
    filename = "tarama.pdf"
    if included and extension == "pdf":
        if any(isinstance(page, PdfPageReference) for page in native_or_images):
            data, failed = merge_pdf_pages(native_or_images, orientation, dpi=dpi, jpeg_quality=jpeg_quality)
            omitted.extend(f"{entries[included[i]].label} — PDF sayfası aktarılamadı." for i in failed)
            included = [key for i, key in enumerate(included) if i not in failed]
        else:
            buffer = BytesIO()
            images_to_pdf(native_or_images, buffer, a4_orientation=orientation, dpi=dpi, jpeg_quality=jpeg_quality)
            data = buffer.getvalue()
        if len(included) == 1:
            filename = f"{page_stem(entries[included[0]])}_tarama.pdf"
    elif len(included) == 1:
        data = rasters[0]
        filename = f"{page_stem(entries[included[0]])}.{extension}"
        mime = "image/png" if extension == "png" else "image/jpeg"
    elif included:
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for number, (key, raster) in enumerate(zip(included, rasters), 1):
                archive.writestr(f"{number:02d}_{page_stem(entries[key])}.{extension}", raster)
        data, filename, mime = buffer.getvalue(), f"sayfalar_{extension}.zip", "application/zip"
    return PreparedOutput(data, filename, mime, included, omitted, notes)


def _remember_selection():
    st.session_state["export_selection"] = list(st.session_state["scan_raster_pages"])


def render_export(entries: dict[str, PageEntry], selected, adjustments, consented,
                  issues, exclusions, get_scan, get_raster, page_stem):
    st.subheader("Dışa aktar")
    extension = st.segmented_control("Çıktı biçimi", ("pdf", "png", "jpg"), default="pdf",
                                     format_func=str.upper, key="output_format")
    if extension is None:
        st.session_state.pop("prepared_output", None)
        return
    use_all = st.checkbox("Listedeki tüm sayfalar", key="export_all")
    previous = st.session_state.get("export_selection", [])
    chosen = [key for key in previous if key in entries]
    if previous and not chosen and not use_all:
        st.info(f"Seçilen sayfa listeden çıkarıldı. Yeni indirme hedefi · {entries[selected].label}")
    st.session_state["export_selection"] = chosen
    st.session_state["scan_raster_pages"] = chosen
    if not use_all:
        st.pills(t("scan_raster_pages"), list(entries), key="scan_raster_pages", selection_mode="multi",
                 format_func=lambda key: entries[key].label, on_change=_remember_selection)
        if not chosen:
            st.caption(f"Önizlenen sayfa kullanılacak · {entries[selected].label}")
    picked = [key for key in entries if use_all or key in (chosen or [selected])]
    orientation, photo_source = "auto", "scan"
    pdf_settings = (300, 95)
    ocr_language = None
    if any(not entries[key].source.is_pdf for key in picked):
        if extension == "pdf":
            orientation = st.selectbox(t("scan_photo_orientation"), ("auto", "portrait", "landscape"),
                                       format_func=lambda value: t(f"orientation_{value}"), key="scan_a4_orientation")
            preset = st.selectbox("PDF kalitesi", tuple(PDF_PRESETS), key="scan_pdf_quality")
            pdf_settings = PDF_PRESETS[preset]
            if st.checkbox("Fotoğraf sayfalarına aranabilir metin ekle", key="scan_searchable_pdf"):
                ocr_language = st.selectbox("OCR dili", ("tur+eng", "tur", "eng"), key="scan_pdf_ocr_language")
                st.caption("Tesseract ve seçilen dil verisi gerekir. OCR çıktısında kalite seçimi çözünürlüğü ayarlar.")
        else:
            photo_source = st.selectbox(t("scan_raster_photo_input"), ("scan", "source"),
                                        format_func=lambda value: t(f"scan_raster_photo_{value}"),
                                        key="scan_raster_photo_source")
    if extension == "pdf" and any(entries[key].source.is_pdf for key in picked):
        st.caption(t("scan_pdf_native_size"))
    label = extension.upper()
    readable = [key for key in picked if key not in issues]
    st.caption(t("scan_output_count", format=label, count=len(readable)))
    if len(readable) != len(picked):
        st.caption(f"{len(picked)} sayfa seçildi · {len(picked) - len(readable)} okunamayan sayfa atlanacak.")
    if readable:
        st.text(" → ".join(entries[key].label for key in readable))
    outside = [entry.label for key, entry in entries.items() if key not in picked]
    if outside:
        st.caption("Seçim dışında · " + ", ".join(outside))
    for reason in exclusions:
        st.caption(reason)
    for key in picked:
        if key in issues:
            st.warning(f"{entries[key].label} — {issues[key]}")

    signature = (extension, orientation, photo_source, pdf_settings, ocr_language, use_all, tuple(chosen), tuple(picked),
                 tuple((key, entry.label, adjustments.get(key), key in consented) for key, entry in entries.items()))
    state = st.session_state
    if state.get("export_signature") != signature:
        state.pop("prepared_output", None)
        state["export_signature"] = signature
    if st.button("Çıktıyı hazırla", type="primary", key=f"prepare_{extension}", width="stretch"):
        state.pop("prepared_output", None)
        with st.spinner(f"{label} hazırlanıyor…"):
            try:
                state["prepared_output"] = prepare_output(entries, picked, extension, orientation, photo_source,
                                                         get_scan, get_raster, page_stem, issues,
                                                         pdf_settings=pdf_settings, ocr_language=ocr_language)
            except (ValueError, TypeError, OSError, cv2.error):
                st.error(t("scan_pdf_error") if extension == "pdf" else t("scan_raster_error"))
    output = state.get("prepared_output")
    if output is None:
        return
    for reason in output.omitted:
        st.warning(f"Çıktı dışında · {reason}")
    for note in output.notes:
        st.caption(note)
    if output.data is None:
        st.info("İndirmeye hazır sayfa yok.")
        return
    st.caption(f"Hazırlanan dosya · {output.filename} · {len(output.included)} sayfa")
    st.caption(f"Dosya boyutu · {len(output.data) / 1024:,.0f} KB")
    st.text(" → ".join(entries[key].label for key in output.included))
    st.download_button(f"{output.filename} indir", data=output.data, file_name=output.filename,
                       mime=output.mime, width="stretch", key="scan_download", on_click="ignore")
