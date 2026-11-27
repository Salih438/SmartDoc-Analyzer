# SmartDoc Analyzer

SmartDoc Analyzer, eğik veya gölgeli çekilmiş belge fotoğraflarını kırpıp okunabilir taramalara dönüştürür. Fotoğrafları mevcut PDF sayfalarıyla aynı listede düzenleyebilir, seçtiğin sayfaları tek PDF veya görsel olarak indirebilirsin.

![Tara ekranında solda eğik ve gölgeli atölye listesinin bulunan sınırı yeşil çizgiyle gösteriliyor, sağda perspektifi düzeltilmiş belge ve malzeme tablosu okunuyor.](docs/oncesi-sonrasi.png)

*Uygulamanın Karşılaştır görünümünden ekran görüntüsü. [Örnek belge](examples/atolye-listesi.jpg) bu proje için üretildi ve yalnızca kurmaca malzeme adları ve miktarlar içeriyor.*

## Kurulum ve ilk tarama

Git ve `uv` kurulu bir bilgisayarda aşağıdaki komutları çalıştır. Temiz kurulum Windows üzerinde Python 3.12.13 ile doğrulandı.

```shell
git clone https://github.com/Salih438/SmartDoc-Analyzer.git
cd SmartDoc-Analyzer
uv venv --python 3.12 .venv
```

Windows PowerShell’de bağımlılıkları kurup uygulamayı başlat.

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Linux veya macOS için aynı komutlarda Python yolu `.venv/bin/python` olur. Tarayıcıda terminalin gösterdiği yerel adresi aç.

1. **Örnek belgeyi dene** düğmesine bas. **Karşılaştır** görünümünde soldaki yeşil çizgi bulunan kâğıt sınırını, sağdaki görüntü indirilecek taramayı gösterir.
2. **Köşeleri düzelt** ile numaralı tutamaçları fareyle veya dokunarak taşı. **Uygula** ile önizlemeyi yenile. İstersen kendi PNG, JPEG veya PDF dosyalarını **Dosya ekle** alanından aynı çalışma listesine al.
3. **Dışa aktar** bölümünde **PDF → Çıktıyı hazırla** yolunu izle. Dahil edilen sayfaların sırasını kontrol et, dosya adına basıp PDF’i aç.

## Girdi ve çıktılar

| İşlem | Sonuç |
|---|---|
| PNG, JPG veya JPEG → PDF | Fotoğraflar seçilen renkli, gri, siyah-beyaz veya orijinal modda A4’e yerleştirilir. Yön ve fotoğraf çözünürlüğü seçilebilir. |
| PDF + fotoğraf veya başka PDF → PDF | Sayfalar çalışma sırasıyla birleştirilir. Kaynak PDF’in boyutu, yönü ve varsa seçilebilir metni korunur. |
| PDF sayfası → PNG/JPG veya PNG ↔ JPG | Tek sayfa doğrudan iner. Birden fazla sayfa sıralı dosya adlarıyla ZIP içine konur. Saydam alanlar beyaz zeminle birleştirilir. |

Sayfa seçimi boşsa önizlenen sayfa kullanılır. **Listedeki tüm sayfalar** ile tamamını dahil edebilirsin. Sıra, seçim veya düzenleme değişince dosyayı yeniden hazırla.

## Görüntü nasıl düzeltiliyor?

JPEG’in EXIF yönü önce uygulanır. Detektör küçültülmüş görüntüde Canny ile kenarları bulur, konturlardan dışbükey dörtgen adayları çıkarır. İlk yöntem yeterli bir sınır vermezse açık kâğıt ile koyu zemin ayrımını kullanan eşikleme denenir. Düşük güvenli bir sayfada kullanıcı köşeleri işaretleyebilir veya tüm fotoğrafı kullanmayı onaylayabilir.

Otomatik ve elle seçilen dört köşe aynı perspektif dönüşümüne girer. OpenCV bu dört noktayı bir dikdörtgenin köşelerine eşleyen matrisi hesaplar ve kaynak fotoğrafı bu matrise göre yeniden örnekler. Gölge azaltma ve kontrast tarama görünümünü değiştirir. PDF sayfaları kendi kadrajlarında kalır. [Deney sonuçları ve teknik notlar](docs/teknik-notlar.md)

## Belge araçları ve koşulları

| Özellik | Ne zaman ve nasıl kullanılır? |
|---|---|
| Çoklu belge ayırma | Tek fotoğrafta sınırları belirgin, birbirine değmeyen kâğıtlar varsa **Belge araçları → Fotoğrafta ayrı belgeleri bul** ile bölgeleri incele. Onayladığın bölgeler ayrı sayfalar olur. |
| Aranabilir PDF | Fotoğraf taramasını PDF olarak dışa aktarırken **Fotoğraf sayfalarına aranabilir metin ekle** seçeneğini aç. Tesseract ve seçilen `tur` ve/veya `eng` dil verisi gerekir. Mevcut PDF sayfaları doğrudan aktarılır. |
| OCR ile tablo aktarımı | **Belge araçları → Sayfadaki tabloyu oku** seçili sayfadaki en büyük uygun çizgili tabloyu okur. Tesseract ve seçilen dil gerekir. Hücreleri kontrol et, gerekirse düzelt, ardından XLSX veya CSV indir. Çizgisiz veya birleşik hücreli tablolar için güvenilir bir aktarım beklenmemeli. |
| Çalışma taslağı | **Çalışma taslağı → Taslağı hazırla** ile sayfa sırasını, belge bölgelerini ve fotoğraf ayarlarını JSON olarak kaydet. Başka oturumda aynı adlı, aynı içerikteki özgün dosyaları yükleyip **Taslağı aç** seçeneğini kullan. Örnek belgeyle oluşturduğun taslak için örneği tekrar açabilirsin. Görüntü ve PDF baytları JSON’a yazılmaz. |

**Gelişmiş analiz** seçili sayfanın parlaklığını, kontrastını ve histogramını gösterir. Fotoğrafta ölçüm kaynağı olarak orijinal görüntü veya düzenlenmiş tarama seçilebilir.

## Testler ve bilinen sınırlar

```powershell
.\.venv\Scripts\python.exe -m pytest -q -ra
```

- Çalışma alanı aynı anda **8 sayfa** alır. Varsayılan sınır dosya başına **200 MB**’tır. Parolalı ya da bozuk dosyalar ve sınırı aşan sayfa aralıkları adlarıyla gösterilir.
- PDF önizlemesinde uzun kenar en çok 1200 pikseldir. PDF’ten görsele aktarım en çok 144 DPI ve 3000 piksel uzun kenar kullanır. Fotoğraftan A4 PDF için 150, 210 ve 300 DPI seçenekleri vardır.
- Düşük kontrast, birbirine değen kâğıtlar ve fotoğrafın dışına taşan kenarlar otomatik tespiti zorlaştırır. Örnek belge ve belgelenmiş sayısal deneyler sentetiktir. Gerçek telefon fotoğraflarını bağımsız etiketlerle değerlendirme yöntemi [teknik notlarda](docs/teknik-notlar.md) yer alır.
- Yerel OCR için Tesseract çalıştırılabilir dosyası `PATH` üzerinde olmalıdır. `tesseract --list-langs` ile dilleri kontrol edebilirsin. `osd` yön algılamada kullanılır. OCR kurulmadan da köşe düzeltme, normal PDF ve görsel aktarımı çalışır.

## Community Cloud dağıtımı

Depo `Salih438/SmartDoc-Analyzer`, dal `main`, giriş dosyası `app/main.py`, Python **3.12**. Python bağımlılıkları [requirements.txt](requirements.txt), Tesseract ve dil dosyaları [packages.txt](packages.txt) üzerinden kurulur. [Streamlit dağıtım kılavuzu](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
