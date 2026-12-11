"""
src/analysis/image_info.py
--------------------------
Goruntu yukleme, kaydetme ve temel istatistiksel bilgi cikarma modulu.

Windows'ta Turkce/Unicode karakterli dizin yollarinda cv2.imread/imwrite
calismayadigindan np.fromfile + cv2.imdecode / cv2.imencode + tofile
kullanilir.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image


SCAN_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
MAX_SCAN_IMAGE_PIXELS = 32_000_000
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Yukleme
# ---------------------------------------------------------------------------

class ImageDecodeError(ValueError):
    """A scan input that can be reported with a specific recovery message."""

    def __init__(self, reason: Literal["empty", "unsupported", "corrupt", "too_many_pixels"]) -> None:
        self.reason = reason
        super().__init__({
            "empty": "Dosya boş. Fotoğrafı yeniden kaydedip tekrar deneyin.",
            "unsupported": "Desteklenmeyen dosya biçimi. PNG, JPG veya JPEG olarak kaydedin.",
            "corrupt": "Görüntü okunamadı. Dosyayı yeniden kaydedin veya başka bir fotoğraf seçin.",
            "too_many_pixels": "Fotoğraf 32 megapiksel sınırını aşıyor. Küçültüp tekrar yükleyin.",
        }[reason])


def load_image_from_bytes(data: bytes, *, filename: str | None = None) -> np.ndarray:
    """Normalize a scan input to BGR uint8. JPEG decoding applies EXIF orientation.

    A 16-bit PNG value is rounded to the nearest value after division by 257.
    PNG alpha is composited onto white after conversion to 8 bits.
    """
    if filename is not None and Path(filename).suffix.lower() not in SCAN_IMAGE_EXTENSIONS:
        raise ImageDecodeError("unsupported")
    if not data:
        raise ImageDecodeError("empty")
    png = data.startswith(_PNG_SIGNATURE)
    try:
        with Image.open(BytesIO(data), formats=["PNG"] if png else None) as header:
            image_format = header.format
            pixel_count = header.width * header.height
    except Image.DecompressionBombError as exc:
        raise ImageDecodeError("too_many_pixels") from exc
    except (OSError, ValueError) as exc:
        raise ImageDecodeError("corrupt") from exc
    if image_format not in {"PNG", "JPEG"}:
        raise ImageDecodeError("unsupported")
    if pixel_count > MAX_SCAN_IMAGE_PIXELS:
        raise ImageDecodeError("too_many_pixels")

    try:
        flag = cv2.IMREAD_UNCHANGED if png else cv2.IMREAD_COLOR
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    except cv2.error as exc:
        raise ImageDecodeError("corrupt") from exc
    if image is None or image.size == 0:
        raise ImageDecodeError("corrupt")
    if image.dtype == np.uint16:
        image = cv2.convertScaleAbs(image, alpha=1 / 257)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.uint16)
        colors = image[:, :, :3].astype(np.uint16)
        return ((colors * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)
    return image


def load_image(path: str | Path) -> np.ndarray:
    """Diskten görüntüyü, kanal sayısını ve bit derinliğini koruyarak okur.

    Problem
    -------
    Windows'ta Turkce / Unicode karakterli dizin yollarinda cv2.imread
    None dondurebilir. Bu fonksiyon np.fromfile + cv2.imdecode kullanarak
    platformdan bagimsiz, karakter kodlamasi sorunsuz yukleme saglar.

    Parametreler
    ------------
    path : str | Path
        Goruntu dosyasinin yolu. PNG, JPG ve JPEG uzantilari desteklenir.

    Dondurur
    --------
    np.ndarray
        Gri (H, W), BGR (H, W, 3) veya BGRA (H, W, 4) görüntü. Kaynağın
        bit derinliği korunur ve EXIF yönü uygulanmaz.

    Basarisiz Olabilir
    ------------------
    - FileNotFoundError : Dosya belirtilen yolda yoksa.
    - ValueError        : Dosya uzantisi desteklenmiyorsa veya OpenCV
                          goruntuyu decode edemiyorsa (bozuk dosya vb.).
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: '{path}'")

    if path.suffix.lower() not in SCAN_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen dosya uzantısı: '{path.suffix}'. "
            f"Desteklenen uzantılar: {SCAN_IMAGE_EXTENSIONS}"
        )

    # Unicode-safe yukleme: dosyayi ham bayt olarak oku, ardindan decode et
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"Görüntü dosyası boş: '{path}'")
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError(
            f"OpenCV goruntuyu decode edemedi: '{path}'. "
            "Dosya bozuk veya desteklenmeyen bir ic format iceriyor olabilir."
        )

    return img


# ---------------------------------------------------------------------------
# Kaydetme
# ---------------------------------------------------------------------------

def save_image(path: str | Path, img: np.ndarray) -> None:
    """Bir goruntu dizisini diske kaydeder.

    Problem
    -------
    Windows'ta Unicode karakterli dizin yollarinda cv2.imwrite basarisiz
    olabilir. Bu fonksiyon cv2.imencode + ndarray.tofile kullanarak
    platformdan bagimsiz kaydetme saglar.

    Parametreler
    ------------
    path : str | Path
        Hedef dosya yolu. PNG, JPG veya JPEG uzantisi olmalidir;
        uzanti encode kalitesini/formatini belirler.
    img : np.ndarray
        Kaydedilecek goruntu dizisi (BGR ya da gri tonlamali).

    Dondurur
    --------
    None

    Basarisiz Olabilir
    ------------------
    - ValueError : Uzanti desteklenmiyorsa veya encode basarisiz olursa.
    - OSError    : Hedef dizin mevcut degilse veya yazma izni yoksa.
    """
    path = Path(path)

    if path.suffix.lower() not in SCAN_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen kayit uzantisi: '{path.suffix}'. "
            f"Desteklenen uzantilar: {SCAN_IMAGE_EXTENSIONS}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    success, buf = cv2.imencode(path.suffix.lower(), img)
    if not success:
        raise ValueError(
            f"cv2.imencode '{path.suffix}' formati icin basarisiz oldu."
        )

    buf.tofile(str(path))


# ---------------------------------------------------------------------------
# Bilgi cikarma
# ---------------------------------------------------------------------------

def get_image_info(img: np.ndarray) -> dict:
    """Goruntuden temel istatistiksel ve yapisal bilgileri cikarir.

    Problem
    -------
    Bir goruntu dizisini hizlica karakterize etmek; boyut, renk derinligi,
    parlaklik ve kontrast gibi tanimlayici metrikleri tek sozlukte sunmak.

    Parametreler
    ------------
    img : np.ndarray
        BGR, gri tonlamali (2-D) ya da herhangi bir sayida kanalli goruntu
        dizisi. uint8 veya float turleri kabul edilir.

    Dondurur
    --------
    dict
        Anahtar-deger ciftleri:

        - width  (int)            : Goruntu genisligi (piksel)
        - height (int)            : Goruntu yuksekligi (piksel)
        - channels (int)          : Kanal sayisi (gri -> 1, BGR -> 3, BGRA -> 4)
        - dtype  (str)            : NumPy veri tipi adi (or. 'uint8')
        - min_pixel (float)       : En dusuk piksel degeri
        - max_pixel (float)       : En yuksek piksel degeri
        - mean_brightness (float) : Ortalama piksel parlakligi (gri kanalda)
        - std_contrast (float)    : Gri kanal standart sapmasi
        - range_contrast (float)  : Gri kanalda (max - min) degeri

    Uyari - float goruntular
    ------------------------
    float32/float64 dizilerde min/max/mean degerleri [0, 1] veya [0, 255]
    disina cikabilir; bu alanlar ham sayisal degeri yansitir, normalize
    edilmis bir aralik garantisi vermez.

    Basarisiz Olabilir
    ------------------
    - TypeError : img bir NumPy dizisi degilse.
    - Tamamen siyah/beyaz goruntulerde std_contrast = 0 doner; bu normal
      bir sonuctur, hata degildir.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"img bir np.ndarray olmalidir, alinan: {type(img)}")

    if img.ndim == 2:
        height, width = img.shape
        channels = 1
        gray = img
    else:
        height, width, channels = img.shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if channels >= 3 else img[:, :, 0]

    gray_float = gray.astype(np.float64)

    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "dtype": str(img.dtype),
        "min_pixel": float(img.min()),
        "max_pixel": float(img.max()),
        "mean_brightness": float(gray_float.mean()),
        "std_contrast": float(gray_float.std()),
        "range_contrast": float(gray_float.max() - gray_float.min()),
    }
