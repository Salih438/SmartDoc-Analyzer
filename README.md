# SmartDoc Analyzer

**Telefonla çekilmiş belge fotoğraflarından temiz taramalar ve çok sayfalı PDF’ler oluştur.**

SmartDoc Analyzer, eğik ve gölgeli belge fotoğraflarını OpenCV ile düzeltir. Fotoğrafları ve PDF sayfalarını aynı çalışma alanında sıralayabilir, taramayı kaynak görüntüyle karşılaştırabilir ve seçtiğin sayfaları dışa aktarabilirsin.

**[Canlı demoyu aç](https://smartdoc-analyzer.streamlit.app/)** · [Yerel kurulum](#yerel-kurulum) · [Teknik notlar ve deneyler](docs/teknik-notlar.md)

![Tara ekranında solda eğik ve gölgeli atölye listesi ile yeşil belge sınırı, sağda perspektifi düzeltilmiş ve aydınlatması iyileştirilmiş tarama.](docs/oncesi-sonrasi.png)

*Canlı demoda kullanılan [örnek atölye listesi](examples/atolye-listesi.jpg) bu proje için üretildi.*

## Demoyu dene

1. **Örnek belgeyi dene** düğmesine bas. **Karşılaştır** görünümünde kaynak fotoğrafı, bulunan belge sınırını ve düzeltilmiş taramayı incele.
2. **Köşeleri düzelt** ile numaralı tutamaçları fareyle veya dokunarak taşı ve **Uygula**’ya bas. İstersen taramayı döndür veya renkli, gri ve siyah-beyaz modları karşılaştır.
3. **Dışa aktar** bölümünde **PDF → Çıktıyı hazırla** yolunu izle. Sayfa sırasını kontrol edip PDF’i indir.

Birden fazla belgeyle denemek için **Dosya ekle** alanına fotoğraf ve PDF yükleyebilir, sayfaları aynı listede düzenleyebilirsin.

## Neler yapabilirsin?

| İşlem | Sonuç |
| --- | --- |
| **Fotoğraf → A4 PDF** | Belgeyi otomatik veya elle kırp, perspektifini düzelt ve renkli, gri, siyah-beyaz ya da orijinal modda aktar. A4 yönünü ve fotoğraf çözünürlüğünü seçebilirsin. |
| **PDF + fotoğraf → PDF** | Seçtiğin sayfaları çalışma sırasıyla birleştir. Kaynak PDF sayfalarının boyutu, yönü ve mevcut seçilebilir metni korunur. |
| **PDF sayfası → PNG/JPG veya PNG ↔ JPG** | Tek sayfayı görsel olarak, birden fazla sayfayı çalışma sırasına göre adlandırılan bir ZIP içinde indir. Saydam alanlar beyaz zeminle birleştirilir. |
| **Fotoğraf → aranabilir PDF** | PDF’e OCR ile metin katmanı ekle. Tesseract ve kullanacağın Türkçe (`tur`) veya İngilizce (`eng`) dil verisi gerekir. |
| **Çizgili tablo → XLSX/CSV** | **Belge araçları → Sayfadaki tabloyu oku** ile seçili sayfadaki en büyük uygun çizgili tabloyu OCR ile çıkar. İndirmeden önce hücreleri kontrol edip düzenleyebilirsin. |

Bir çıktı için sayfa seçmezsen önizlenen sayfa kullanılır. **Listedeki tüm sayfalar** ile tamamını dahil edebilirsin. Sıralama, seçim veya düzenleme değiştiğinde çıktıyı yeniden hazırla.

**Belge araçları** tek karedeki birbirine değmeyen, sınırları belirgin kâğıtları ayrı sayfalara dönüştürebilir. **Gelişmiş analiz**, seçili sayfanın parlaklığını, kontrastını ve histogramını gösterir. **Çalışma taslağı**, sıra ve düzenleme ayarlarını JSON olarak kaydeder. Taslağı yeniden açarken aynı kaynak dosyaları yüklemen gerekir.

## Görüntü işleme nasıl çalışıyor?

1. **Girdiyi hazırla.** JPEG’in EXIF yönü uygulanır ve görüntünün tespit için küçültülmüş bir kopyası hazırlanır.
2. **Belgeyi bul.** Canny kenar haritasından konturlar ve dışbükey dörtgen adayları çıkarılır. Alan ve köşe geometrisi gibi ölçütlerle adaylar puanlanır. İlk yöntem güvenilir sonuç vermezse eşikleme denenir. Gerekirse dört köşeyi elle belirleyebilir veya tüm fotoğrafı kullanmayı onaylayabilirsin.
3. **Perspektifi düzelt.** OpenCV, belgenin dört köşesini bir dikdörtgene eşleyen dönüşüm matrisini hesaplar. Gölge azaltma, kontrast ve tarama modu çıktı görünümünü belirler.

Uygulama Python, OpenCV, NumPy ve Streamlit kullanır. Görüntü işleme `src/`, arayüz `app/`, deneyler ve komut satırı araçları `scripts/`, otomatik testler `tests/` altında yer alır. [Algoritmalar, metrikler ve deney sonuçları](docs/teknik-notlar.md)

## Yerel kurulum

Git ve `uv` kurulu bir bilgisayarda depoyu klonla ve Python 3.12 ortamını oluştur.

```shell
git clone https://github.com/Salih438/SmartDoc-Analyzer.git
cd SmartDoc-Analyzer
uv venv --python 3.12 .venv
```

**Windows PowerShell**

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

**Linux ve macOS**

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app/main.py
```

Tarayıcıda terminalin gösterdiği adresi aç. Yerel OCR kullanacaksan Tesseract’ı `PATH` üzerinde erişilebilir kıl ve `tesseract --list-langs` ile dil verilerini kontrol et. `osd` yön algılamada kullanılır. Tarama, köşe düzenleme ve standart PDF veya görsel çıktısı OCR kurulmadan da çalışır.

## Testler ve bilinen sınırlar

Python ortamında testleri `python -m pytest -q -ra` ile çalıştır.

- **Yükleme.** Çalışma alanı en fazla 8 sayfa alır. Varsayılan dosya sınırı 200 MB’tır. Fotoğraflar en fazla 32 megapiksel olabilir. Bozuk ve parola korumalı dosyalar ile sınır dışında kalan sayfa aralıkları arayüzde bildirilir.
- **Çözünürlük.** PDF önizlemesinde uzun kenar en çok 1200 pikseldir. PDF’ten görsel aktarımı 144 DPI ve 3000 piksel uzun kenarla sınırlıdır. Fotoğraftan A4 PDF için 150, 210 ve 300 DPI seçenekleri vardır.
- **Tespit ve OCR.** Düşük kontrast, kadraj dışına taşan kenarlar ve birbirine değen kâğıtlar tespiti zorlaştırır. Tablo aktarımı belirgin ızgaralı tablolar içindir. Birleşik hücreler ve çizgisiz tablolar güvenilir sonuç vermeyebilir.
- **Excel.** OCR hücreleri varsayılan olarak metindir. Adet gibi tam sayıları formüllerde kullanmak için tablo ekranındaki sayısal hücre seçeneğini aç. Başında sıfır olan kodlar ve 15 basamaktan uzun değerler metin olarak kalır.
- **Değerlendirme.** Belgelenmiş ölçümler sentetik sahnelere dayanır. Gerçek telefon fotoğraflarını bağımsız köşe etiketleriyle ölçme yöntemi [teknik notlarda](docs/teknik-notlar.md) yer alır.

## Dağıtım

Streamlit Community Cloud giriş dosyası `app/main.py`, dal `main`. Yerel kurulum Python 3.12 ile doğrulandı. Python paketleri [requirements.txt](requirements.txt), Tesseract ve dil paketleri [packages.txt](packages.txt) dosyasından kurulur.
