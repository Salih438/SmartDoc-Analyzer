"""Save and restore workspace edits without copying the original uploads."""

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import json

from app.workspace import PhotoAdjustment, UploadSource, add_split_sources, resolve_page, split_source_id
from src.analysis.image_info import load_image_from_bytes
from src.document.perspective import validate_manual_corners
from src.scan import SCAN_MODES


@dataclass
class WorkspaceDraft:
    order: list[str]
    selected: str | None
    excluded: set[str]
    consented: set[str]
    adjustments: dict[str, PhotoAdjustment]
    splits: dict[str, tuple]


def draft_bytes(sources: dict[str, UploadSource], state: WorkspaceDraft) -> bytes:
    source_ids = {source_id: (index, 0) for index, source_id in enumerate(sources)}
    for parent, regions in state.splits.items():
        for segment in range(1, len(regions) + 1):
            source_ids[split_source_id(parent, segment)] = (source_ids[parent][0], segment)

    def reference(page_id):
        source_id, _, index = page_id.rpartition("_")
        return (*source_ids[source_id], int(index))

    data = {
        "version": 1,
        "sources": [[source.filename, source.digest] for source in sources.values()],
        "order": [reference(key) for key in state.order],
        "selected": reference(state.selected) if state.selected else None,
        "excluded": [reference(key) for key in sorted(state.excluded)],
        "consented": [reference(key) for key in sorted(state.consented)],
        "adjustments": [[reference(key), asdict(value)] for key, value in state.adjustments.items()],
        "splits": [[source_ids[key][0], regions] for key, regions in state.splits.items()],
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def _match_sources(records, sources: dict[str, UploadSource]) -> list[str]:
    available = defaultdict(deque)
    for source_id, source in sources.items():
        available[(source.filename, source.digest)].append(source_id)
    matched = []
    for name, digest in records:
        if not isinstance(name, str) or not isinstance(digest, str):
            raise TypeError("Geçersiz dosya bilgisi.")
        if not available[(name, digest)]:
            raise ValueError(f"Taslaktaki özgün dosyayı tekrar yükleyin: {name}")
        matched.append(available[(name, digest)].popleft())
    return matched


def _read_adjustment(data, shape: tuple[int, ...]) -> PhotoAdjustment:
    adjustment = PhotoAdjustment(**data)
    if (
        type(adjustment.turns) is not int or not 0 <= adjustment.turns <= 3
        or type(adjustment.shadow) is not bool or type(adjustment.full_frame) is not bool
        or type(adjustment.contrast) is not int or not 60 <= adjustment.contrast <= 160
        or adjustment.mode not in SCAN_MODES
    ):
        raise ValueError("Taslakta geçersiz fotoğraf ayarı var.")
    if adjustment.corners is not None:
        corners = validate_manual_corners(adjustment.corners, shape)
        return PhotoAdjustment(**{**data, "corners": tuple(map(tuple, corners.tolist()))})
    return adjustment


def read_draft(data: bytes, sources: dict[str, UploadSource]) -> WorkspaceDraft:
    """Match a manifest to uploads and validate the entire draft before applying it."""
    try:
        raw = json.loads(data)
        if not isinstance(raw, dict) or raw.get("version") != 1:
            raise ValueError("Bu taslak sürümü desteklenmiyor.")
        matched = _match_sources(raw["sources"], sources)

        def original_id(index):
            if type(index) is not int or not 0 <= index < len(matched):
                raise ValueError("Taslakta geçersiz kaynak numarası var.")
            return matched[index]

        shapes: dict[str, tuple[int, ...]] = {}

        def photo_shape(source):
            if source.is_pdf:
                raise ValueError("Fotoğraf ayarı bir PDF sayfasına uygulanamaz.")
            if source.digest not in shapes:
                shapes[source.digest] = load_image_from_bytes(source.data, filename=source.filename).shape
            return shapes[source.digest]

        splits = {}
        for index, regions in raw["splits"]:
            parent = original_id(index)
            if parent in splits or not isinstance(regions, list) or not 1 <= len(regions) <= 8:
                raise ValueError("Taslakta geçersiz belge bölümü var.")
            shape = photo_shape(sources[parent])
            splits[parent] = tuple(tuple(map(tuple, validate_manual_corners(points, shape).tolist()))
                                   for points in regions)
        expanded = add_split_sources(sources, splits)

        def page_id(ref):
            source_index, segment, page_index = ref
            key = original_id(source_index)
            if type(segment) is not int or segment < 0 or type(page_index) is not int or page_index < 0:
                raise ValueError("Taslakta geçersiz sayfa numarası var.")
            if segment:
                key = split_source_id(key, segment)
            key = f"{key}_{page_index}"
            if resolve_page(key, expanded) is None:
                raise ValueError("Taslakta bulunamayan bir sayfa var.")
            return key

        adjustments = {
            f"{split_source_id(parent, segment)}_0": PhotoAdjustment(corners=region)
            for parent, regions in splits.items()
            for segment, region in enumerate(regions, 1)
        }
        for ref, adjustment in raw["adjustments"]:
            key = page_id(ref)
            adjustments[key] = _read_adjustment(adjustment, photo_shape(resolve_page(key, expanded).source))
        order = list(dict.fromkeys(map(page_id, raw["order"])))
        selected = page_id(raw["selected"]) if raw["selected"] is not None else None
        return WorkspaceDraft(order, selected, set(map(page_id, raw["excluded"])),
                              set(map(page_id, raw["consented"])), adjustments, splits)
    except (KeyError, TypeError) as exc:
        raise ValueError("SmartDoc taslağı eksik veya dosya yapısı geçersiz.") from exc
