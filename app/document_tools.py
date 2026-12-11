"""Optional editing tools for the existing scan workspace."""

from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.components.image_viewer import display_image
from app.draft import WorkspaceDraft, draft_bytes, read_draft
from app.workspace import PhotoAdjustment, split_source_id
from src.analysis.document_tools import page_fingerprint, photo_warnings, similar_pages, split_documents
from src.ocr.table import extract_table, table_csv, table_xlsx


@st.cache_data(show_spinner=False, max_entries=16)
def capture_warnings(_image: np.ndarray, content_key: str, corners: tuple | None) -> tuple[str, ...]:
    return photo_warnings(_image, np.array(corners) if corners is not None else None)


def _render_split(page_id, page, adjustments, excluded):
    if page.entry.source.is_pdf or page.entry.source.segment is not None or page.image is None:
        return
    parent, _, _ = page_id.rpartition("_")
    splits = st.session_state.setdefault("document_splits", {})
    if parent in splits:
        st.caption("Bu fotoğraftan ayrılan belgeler sayfa listesinde.")
        return
    if st.button("Fotoğrafta ayrı belgeleri bul", key=f"find_splits_{page_id}"):
        try:
            with st.spinner("Ayrı belge sınırları aranıyor…"):
                candidates = split_documents(page.image)
        except (ValueError, cv2.error):
            st.session_state.pop("split_proposals", None)
            st.error("Fotoğraf bölümleri hesaplanamadı. Farklı bir çekim deneyin.")
            return
        st.session_state["split_proposals"] = (page_id, candidates)
    proposal = st.session_state.get("split_proposals")
    if proposal is None or proposal[0] != page_id:
        return
    candidates = proposal[1]
    if len(candidates) < 2:
        st.info("En az iki ayrı belge sınırı bulunamadı. Belgeleri açık renkli kâğıt ve daha koyu zeminle, aralıklı çekin.")
        return
    overlay = page.image.copy()
    for number, corners in enumerate(candidates, 1):
        points = np.rint(corners).astype(np.int32)
        width = max(2, max(overlay.shape[:2]) // 250)
        cv2.polylines(overlay, [points], True, (175, 70, 60), width)
        label = tuple(np.rint(points.mean(axis=0)).astype(int))
        cv2.putText(overlay, str(number), label, cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.65, max(overlay.shape[:2]) / 1200), (100, 30, 20), width + 1, cv2.LINE_AA)
    display_image(st, overlay, "Ayrılabilecek belge sınırları", max_dimension=720, width="content")
    chosen = st.multiselect("Eklenecek belgeler", range(1, len(candidates) + 1),
                            default=list(range(1, len(candidates) + 1)), key=f"split_choices_{page_id}")
    if st.button("Seçilenleri ayrı sayfa olarak ekle", disabled=not chosen, key=f"apply_splits_{page_id}"):
        regions = tuple(tuple(map(tuple, candidates[index - 1].tolist())) for index in sorted(chosen))
        splits[parent] = regions
        new_ids = [f"{split_source_id(parent, segment)}_0" for segment in range(1, len(regions) + 1)]
        for key, region in zip(new_ids, regions):
            adjustments[key] = PhotoAdjustment(corners=region)
        excluded.add(page_id)
        order = st.session_state["scan_page_order"]
        position = order.index(page_id)
        st.session_state["scan_page_order"] = order[:position] + new_ids + order[position + 1:]
        st.session_state["scan_selected_page"] = new_ids[0]
        st.session_state.pop("split_proposals", None)
        st.rerun()


def _show_duplicates(entries, signature, visual, excluded, consented):
    if st.button("Benzer sayfaları bul", key="find_duplicates", disabled=len(entries) < 2):
        fingerprints = {}
        with st.spinner("Sayfalar karşılaştırılıyor…"):
            for key in entries:
                try:
                    fingerprints[key] = page_fingerprint(visual(key))
                except (ValueError, cv2.error):
                    continue
        pairs = [(a, b) for a, b in combinations(fingerprints, 2) if similar_pages(fingerprints[a], fingerprints[b])]
        st.session_state["duplicate_proposals"] = (signature, pairs)
    result = st.session_state.get("duplicate_proposals")
    if result is None or result[0] != signature:
        return
    pairs = result[1]
    if not pairs:
        st.info("Belirgin benzer bir sayfa çifti bulunmadı.")
        return
    first, second = st.selectbox(
        "Karşılaştırılacak sayfalar", pairs, key="duplicate_pair",
        format_func=lambda pair: f"{entries[pair[0]].label} ↔ {entries[pair[1]].label}",
    )
    for column, key in zip(st.columns(2), (first, second)):
        with column:
            try:
                display_image(st, visual(key), entries[key].label, max_dimension=400, width="content")
            except (ValueError, cv2.error):
                st.warning("Bu sayfanın önizlemesi alınamadı.")
            if st.button("Bu sayfayı listeden çıkar", key=f"exclude_duplicate_{key}"):
                excluded.add(key)
                consented.discard(key)
                st.session_state.pop("duplicate_proposals", None)
                st.rerun()


def _render_table(page_id, signature, visual):
    lang = st.selectbox("Tablo OCR dili", ("tur+eng", "tur", "eng"), key="tabular_ocr_lang")
    table_key = (page_id, signature, lang)
    if st.button("Sayfadaki tabloyu oku", key=f"extract_table_{page_id}"):
        st.session_state.pop("table_result", None)
        try:
            with st.spinner("Tablo okunuyor…"):
                rows = extract_table(visual(page_id), lang)
            revision = st.session_state.get("table_revision", 0) + 1
            st.session_state["table_revision"] = revision
            st.session_state["table_result"] = (table_key, rows, revision)
        except (RuntimeError, ValueError, cv2.error) as exc:
            st.error(str(exc))
    result = st.session_state.get("table_result")
    if result is None or result[0] != table_key:
        return
    _, rows, revision = result
    columns = [f"Sütun {index}" for index in range(1, len(rows[0]) + 1)]
    editable = pd.DataFrame(rows, columns=columns)
    st.caption("Hücreleri kontrol edip düzenleyin. Excel ve CSV, ekranda düzenlenen hücreleri kullanır.")
    edited = st.data_editor(editable, key=f"table_edit_{revision}", hide_index=True, width="stretch")
    values = edited.fillna("").astype(str).values.tolist()
    convert_integers = st.checkbox(
        "Tam sayıları Excel’de sayısal hücre olarak kaydet",
        key="table_convert_integers",
        help="Başında sıfır bulunan kodlar ve 15 basamaktan uzun değerler metin olarak kalır.",
    )
    excel, csv = st.columns(2)
    excel.download_button("Excel indir", table_xlsx(values, convert_integers=convert_integers), "tablo.xlsx",
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                          key="table_xlsx", on_click="ignore")
    csv.download_button("CSV indir", table_csv(values), "tablo.csv", "text/csv",
                        key="table_csv", on_click="ignore")


def render_document_tools(entries, selected, page, get_scan, get_source, adjustments, excluded, consented):
    def visual(key):
        entry = entries[key]
        if not entry.source.is_pdf:
            scan = get_scan(key)
            if scan.scan is not None:
                return scan.scan
        return get_source(entry)

    signature = tuple((key, adjustments.get(key), key in consented) for key in entries)
    with st.expander("Belge araçları"):
        _render_split(selected, page, adjustments, excluded)
        _show_duplicates(entries, signature, visual, excluded, consented)
        st.caption("Tablo okuma, seçili sayfadaki çizgili tablolar için OCR kullanır.")
        _render_table(selected, (adjustments.get(selected), selected in consented), visual)


def render_draft(sources, draft: WorkspaceDraft):
    state = st.session_state
    with st.expander("Çalışma taslağı"):
        st.caption("Taslak sayfa sırasını ve düzenlemeleri saklar. Devam etmek için özgün dosyaları yeniden yükleyin.")
        if st.button("Taslağı hazırla", key="prepare_workspace_draft", disabled=not sources):
            state["workspace_draft_ready"] = True
        if sources and state.get("workspace_draft_ready"):
            st.download_button("Taslağı indir", draft_bytes(sources, draft), "smartdoc-taslak.json",
                               "application/json", key="download_workspace_draft", on_click="ignore")
        upload = st.file_uploader("Taslak dosyası", type=("json",), key="workspace_draft_file")
        if st.button("Taslağı aç", key="restore_workspace_draft", disabled=upload is None):
            try:
                restored = read_draft(upload.getvalue(), sources)
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
                return
            state.update(
                scan_page_order=restored.order, scan_selected_page=restored.selected,
                scan_excluded_pages=restored.excluded, scan_consented_pages=restored.consented,
                scan_adjustments=restored.adjustments, document_splits=restored.splits,
                scan_undo={}, page_status={},
            )
            for key in ("scan_edit_page", "prepared_output", "export_signature", "export_selection",
                        "duplicate_proposals", "table_result", "split_proposals"):
                state.pop(key, None)
            state["draft_restored"] = True
            st.rerun()
        if state.pop("draft_restored", False):
            st.success("Sayfa sırası ve düzenlemeler geri yüklendi.")
