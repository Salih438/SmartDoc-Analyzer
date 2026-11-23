"""Small synthetic PDF pages with selectable text for workspace tests."""

from __future__ import annotations


def write_pdf(objects: list[bytes], extra_trailer: bytes = b"") -> bytes:
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(result)
    result.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(
        f"trailer\n<< /Root 1 0 R /Size {len(offsets)} ".encode()
        + extra_trailer
        + f">>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(result)


def pdf_objects(pages: list[tuple[str, int, int, int]]) -> list[bytes]:
    kids = " ".join(f"{4 + 2 * index} 0 R" for index in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, (label, width, height, rotation) in enumerate(pages):
        objects.append((
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Rotate {rotation} /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {5 + 2 * index} 0 R >>"
        ).encode())
        text = f"BT /F1 24 Tf 35 {height - 55} Td ({label}) Tj ET".encode()
        objects.append(f"<< /Length {len(text)} >>\nstream\n".encode() + text + b"\nendstream")
    return objects


def sample_pdf(*pages: tuple[str, int, int, int]) -> bytes:
    return write_pdf(pdf_objects(list(pages)))
