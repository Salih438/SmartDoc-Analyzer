"""Page identities and capacity for the shared Scan and Advanced workspace."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

from app.i18n import t
from src.scan import ScanMode


@dataclass(frozen=True)
class UploadSource:
    filename: str
    label: str
    data: bytes = field(repr=False)
    digest: str
    page_count: int = 1
    is_pdf: bool = False
    issue: str | None = None
    segment: int | None = None
    segment_corners: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class PageEntry:
    source: UploadSource
    index: int

    @property
    def label(self) -> str:
        if self.source.is_pdf:
            return t("pdf_page_label", name=self.source.label, number=self.index + 1)
        return self.source.label

    @property
    def content_key(self) -> str:
        key = f"{self.source.digest}_{self.index}"
        if self.source.segment_corners is not None:
            return f"{key}_{self.source.segment_corners}"
        return key


@dataclass(frozen=True)
class PhotoAdjustment:
    corners: tuple[tuple[float, float], ...] | None = None
    turns: int = 0
    mode: ScanMode = "color"
    shadow: bool = True
    contrast: int = 100
    full_frame: bool = False


def split_source_id(parent_id: str, segment: int) -> str:
    return f"{parent_id}~{segment}"


def add_split_sources(sources, splits):
    """Expose selected regions as pages using the original photo bytes."""
    expanded = {}
    for key, source in sources.items():
        expanded[key] = source
        for segment, corners in enumerate(splits.get(key, ()), 1):
            expanded[split_source_id(key, segment)] = replace(
                source, label=f"{source.label} · Belge {segment}", segment=segment, segment_corners=corners,
            )
    return expanded


def resolve_page(page_id: str, sources: dict[str, UploadSource]) -> PageEntry | None:
    source_id, _, number = page_id.rpartition("_")
    if source_id in sources and number.isdecimal():
        source = sources[source_id]
        index = int(number)
        if index < source.page_count:
            return PageEntry(source, index)
    return None


def _remaining_ranges(count: int, used: set[int]) -> str:
    ranges = []
    start = 0
    for end in [*sorted(used), count]:
        if start < end:
            ranges.append(str(end) if start + 1 == end else f"{start + 1}–{end}")
        start = end + 1
    return ", ".join(ranges)


def queue_pages(
    sources: dict[str, UploadSource], previous: list[str], excluded: set[str], limit: int,
) -> tuple[dict[str, PageEntry], list[str]]:
    """Keep existing order, append new entries, and describe overflow as ranges."""
    pages = {}
    used = defaultdict(set)
    for page_id in excluded:
        entry = resolve_page(page_id, sources)
        if entry is not None:
            used[page_id.rsplit("_", 1)[0]].add(entry.index)
    for page_id in previous:
        if len(pages) >= limit:
            break
        entry = resolve_page(page_id, sources)
        if entry is not None and page_id not in excluded:
            pages[page_id] = entry
            used[page_id.rsplit("_", 1)[0]].add(entry.index)

    overflow = []
    for source_id, source in sources.items():
        occupied = used[source_id]
        for index in range(source.page_count):
            if len(pages) >= limit:
                break
            if index not in occupied:
                pages[f"{source_id}_{index}"] = PageEntry(source, index)
                occupied.add(index)
        if len(occupied) < source.page_count:
            overflow.append(
                t("pdf_page_range", name=source.label, pages=_remaining_ranges(source.page_count, occupied))
                if source.is_pdf else source.label
            )
    return pages, overflow
