# SmartDoc Analyzer

SmartDoc Analyzer, telefonla çekilen belge fotoğraflarını düzeltir ve mevcut PDF sayfalarıyla birleştirir. Seçtiğin sayfaları tek PDF, PNG veya JPG olarak alabilirsin. Belge sınırı ve perspektif düzeltmesi OpenCV ile hesaplanır.

## Kurulum ve çalıştırma

Windows çalışma kopyası Python 3.14.3 ve `uv` ile doğrulandı. İlk kurulumda proje kökünde şu iki komutu çalıştır.

```powershell
uv venv --python 3.14 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

Standart Python kurulumunda aynı ortamı `python -m venv .venv` ve `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` ile oluşturabilirsin. Ortam zaten hazırsa doğrudan uygulamayı başlat.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Test komutu `.\.venv\Scripts\python.exe -m pytest -q -rs`.

**Tara** ekranına bir arada PDF, PNG, JPG ve JPEG yükleyebilirsin. Çalışma listesi bir seferde en fazla **8 sayfa** gösterir. Fotoğraf bir sayfa yer tutar, PDF’in her sayfası ayrı yer tutar. Streamlit’in varsayılan dosya boyutu sınırı **dosya başına 200 MB**. Sayfa sınırında bekleyen dosya adları ve PDF sayfa aralıkları gösterilir. Parola korumalı veya okunamayan PDF’ler dosya adıyla bildirilir.

**Dosya ekle** alanına dosyaları tek seçimde veya art arda ekle. **Sayfalar** listesinden önizle, sırala, çıkar veya geri ekle. Liste doluyken geri eklediğin sayfaya yer açmak için son sıradaki sayfa beklemeye geçer. Telefonda sayfa listesi açılıp kapanır. Aynı adlı dosyalar numarayla ayrılır. Okunamayan girdinin yanında hata nedeni görünür.

Fotoğrafın önizlemesinde **Köşeleri düzelt** seçeneğini aç. İşaretli bir dörtgen varsa numaralı köşeleri sürükle. Boş görüntüde sol üstten başlayıp belge çevresinde ilerleyerek dört nokta seç. **Uygula** ile düzeltmeyi kaydet, **Vazgeç** ile taslağı kapat veya bir otomatik aday varsa **Otomatik köşelere dön**. **90° döndür** düğmesi çıktı yönünü değiştirir. Ayarlar oturumda fotoğrafın sayfa kimliğiyle saklanır.

**Karşılaştır** kaynak ve taramayı yan yana gösterir. **Işık ve kontrast** altında gölge azaltmayı açıp kapatabilir, kontrastı %60–160 arasında değiştirebilirsin. **Orijinale dön** kırpılmamış, döndürülmemiş kaynak fotoğrafı getirir. **Geri al** o fotoğraftaki son düzenlemeyi geri alır. **Toplu düzenle** ile fotoğrafları ve ortak modu seçip **Seçili sayfalara uygula** düğmesine bas. Her fotoğraf kendi köşelerini ve yönünü korur.

**Dışa aktar** alanında biçimi seç. Boş sayfa seçimi önizlediğin sayfayı kullanır. Belirli sayfaları işaretleyebilir veya **Listedeki tüm sayfalar** seçeneğini açabilirsin. Çıktı sırasını kontrol edip **Çıktıyı hazırla** düğmesine bas. Hazırlanan dosyanın altında gerçek sayfa sırası ve atlananların nedenleri görünür. Sıra, seçim veya düzenleme değişince yeni dosyayı tekrar hazırla.

| Çıktı | Davranış |
|---|---|
| PDF | Fotoğraflar seçilen tarama moduyla A4 sayfalara yerleşir. Kaynak PDF sayfaları özgün boyutunu, yönünü ve mevcut seçilebilir metnini korur. A4 yönü fotoğraflara uygulanır. |
| PNG veya JPG | Tek sayfa doğrudan görüntü olarak iner. Birden çok sayfa çalışma sırasına göre `01_`, `02_` önekleriyle ZIP içine konur. Hazır taramada köşeler, yön, mod ve ışık ayarları uygulanır. Tarama onaylanmamışsa kaynak fotoğraf kullanılır ve bu seçim indirmeden önce bildirilir. Düzenlenmiş sayfayı da özgün haliyle çevirmek için **Kaynak fotoğraf** seç. |

PDF sayfaları `pypdfium2` ile açılır ve birleştirilir. Önizleme yalnızca seçili PDF sayfasını görüntüye dönüştürür ve uzun kenarı 1200 pikselle sınırlar. PNG/JPG dışa aktarımı seçili PDF sayfalarını 144 DPI’a kadar işler ve uzun kenarı 3000 pikselle sınırlar.

### Belge araçları

- **Çekim kalitesi** karanlık, düşük ayrıntı, olası yansıma veya kadraja yakın köşe için kontrol önerir. Uyarılar taramayı engellemez.
- **Fotoğrafta ayrı belgeleri bul** ile birbirine değmeyen fiş veya kâğıt sınırlarını önizle. Seçilen bölgeler ayrı tarama sayfaları olur. Kaynak fotoğraf, çıkarılan sayfalar bölümünden geri getirilebilir.
- **Benzer sayfaları bul** sayfa çiftlerini yan yana gösterir. Kullanıcı istediği sayfayı listeden çıkarabilir.
- **Sayfadaki tabloyu oku** seçili fotoğraf veya PDF sayfasındaki en büyük çizgili tabloyu okur. Hücreleri kontrol edip düzenledikten sonra XLSX veya CSV indir. Tesseract ve seçilen dil verisi gerekir.
- **PDF kalitesi** fotoğraflarda 300, 210 veya 150 DPI seçenekleri sunar. Hazırlanan çıktının boyutu indirme alanında görünür. **Fotoğraf sayfalarına aranabilir metin ekle** seçeneği OCR katmanı oluşturur. Mevcut PDF sayfaları özgün boyutu, yönü ve metniyle aktarılır.
- **Çalışma taslağı** sayfa sırasını, ayrılan belge sınırlarını ve fotoğraf düzenlemelerini JSON olarak kaydeder. Devam etmek için aynı özgün dosyaları yeniden yükle, taslağı seç ve **Taslağı aç** düğmesine bas. Taslak fotoğraf veya PDF baytlarını içermez.

**Gelişmiş analiz** seçili sayfayı açar. Ortalama parlaklık, gri düzey standart sapması ve histogramı fotoğrafın orijinalinden veya düzenlenmiş taramasından okuyabilirsin. PDF için ölçüm önizleme piksellerinden hesaplanır. Karma PDF içinde kaynak sayfaların metni seçilebilir kalır. Fotoğraf sayfaları görüntü olarak kaydedilir.

Web’deki fotoğraf taraması ve `python scripts/run_scan.py <dosya-veya-klasör> --pdf tarama.pdf` aynı görüntü okuyucusunu kullanır. CLI PNG, JPG ve JPEG girdileri alır. JPEG’in EXIF yönü bir kez uygulanır. Gri PNG’ler üç kanala çevrilir, 16 bit PNG değerleri 257’ye bölünüp en yakın 8 bit değerine yuvarlanır ve saydam PNG’ler beyaz zeminle birleştirilir. CLI, klasör taramasında PDF’e alınamayan dosyaları adlarıyla bildirir ve işlenebilen sayfaları kaydeder.

OCR sekmesi Tesseract sistem uygulaması ve uygun dil verileri gerektirir. `tur`, `eng` ve `osd` dosyaları kurulu olmalıdır; OCR bağımlılığı eksikse sekme Türkçe bilgilendirme verir ve diğer sekmeler çalışmaya devam eder. Tesseract Python paketi `requirements.txt` içindedir, ancak Tesseract ikilisi ayrıca kurulmalıdır.

## Yayın öncesi doğrulama

Chromium kabul testinde iki PDF, üç sentetik fotoğraf ve bir bozuk PNG yüklendi. Belge adayı bulunmayan fotoğraf elle düzeltildi, 90° döndürüldü ve iki fotoğrafa gri mod uygulandı. Bozuk sayfa çıkarılınca bekleyen son PDF sayfası listeye girdi. İndirilen sekiz sayfalık PDF yeniden açıldığında üç fotoğrafın pikselleri beklenen taramayla eşleşti. Beş kaynak sayfanın boyutları, yönleri ve metinleri korundu. Üç JPG içeren ZIP'in dosya adları ve içerikleri de çalışma sırasıyla eşleşti. Mobil kontroller 360 ve 390 px Chromium emülasyonunda yapıldı.

Üç sabit sentetik girdide (`01-otomatik.png`, `01-Sunum.png`, `02-Kalite.png`) ilk yükleme, üçüncü sayfaya geçiş ve gri moda geçiş Streamlit AppTest ile ölçüldü. Süreler tek yerel koşunun sunucu tarafı süreleridir.

| İşlem | Önce | Sonra |
|---|---:|---:|
| İlk yükleme | 787 ms | 178 ms |
| Üçüncü sayfaya geçiş | 154 ms | 151 ms |
| Tarama modunu değiştirme | 338 ms, üç sayfa yeniden işlendi | 65 ms, bir sayfa yeniden işlendi |
| Üç sayfalı PDF | İlk yükleme içinde 455 ms kodlama | Hazırlama düğmesinden dosyaya 629 ms, bunun 451 ms'si kodlama |

Hazırlama, eski indirmeyi geçersiz kılma, toplu düzenleme, geri alma ve sayfa sınırında geri ekleme için regresyonlar `tests/test_release_workspace.py` içindedir.

## Gerçek telefon fotoğraflarıyla değerlendirme

Kendi çektiğin PNG, JPG veya JPEG fotoğrafları `data/test/` altına koy. Yakın kadraj, gölge, eğik çekim ve karmaşık arka plan için ayrı örnekler kullan. Örneğin `golge.jpg` için referans dörtgeni `golge.corners.json` dosyasına yaz.

```json
{"scenario":"shadow","has_document":true,"corners":[[120,90],[970,140],[895,1280],[150,1200]]}
```

Koordinatlar EXIF yönü uygulanmış kaynak fotoğrafta, sol üstten başlayan saat yönündeki piksel konumlarıdır. Örnek koordinatları kendi fotoğrafına göre etiketle. Belgesiz bir `zemin.jpg` için `zemin.corners.json` içinde `{"scenario":"no_document","has_document":false}` kullan. Elle yapılan düzeltmeyi karşılaştırmak için uygulamadaki **Manuel köşeleri JSON indir** düğmesiyle kaydedilen `golge.manual.corners.json` dosyasını fotoğrafın yanına koy. Referans köşe etiketini bağımsız hazırla. OCR değerlendirmesi için isteğe bağlı `golge.txt` ekle.

```powershell
.\.venv\Scripts\python.exe scripts/run_real_eval.py
```

`results/real_eval.csv` otomatik tespiti, `results/real_eval_manual.csv` elle girilen köşeleri raporlar. Köşe etiketi olan karelerde IoU ve ortalama köşe hatası hesaplanır. Aday bulunmadığında IoU sıfır ve köşe hatası boştur. `Yanlis_kabul`, belgesiz karelerde otomatik tespit `ok` verdiğinde 1 olur. Çıktı yerini değiştirmek için `--data-dir` ve `--out-dir` kullanılabilir. OCR’ın sentetik deneyi için `python scripts/run_ocr_experiments.py` çalıştırılabilir.

## Modüller

- `src/analysis/`: Unicode uyumlu dosya I/O, görüntü bilgisi ve histogram.
- `src/document/`: belge tespiti, köşe sıralama ve perspektif dönüşümü.
- `src/preprocessing/`, `src/segmentation/`: gri dönüşüm, iyileştirme, filtre, keskinleştirme, eşikleme ve morfoloji.
- `src/evaluation/`: sentetik sahneler, gürültü, metrikler ve CSV deneyleri.
- `src/pipeline.py`: yapılandırılabilir görüntü işleme hattı.
- `app/`: sunum katmanı; algoritmalar `src/` içinde kalır.

## Referans maskesi ve deney notları

Belge ve metin GT'si aynı geometrik tariflerden bağımsız çizimlerle üretilir: belge 4× çözünürlükte LINE_AA, GT ise 4× LINE_8 ile çizilir; GT'de en az %50 piksel alanı kaplayan örnek 255 yapılır. Son karşılaştırmada `doc <= 127` foreground sayısı 313,753, GT foreground 313,785, kesişim 313,748 ve farklı piksel sayısı 42 / 3,628,800 (%0.001157) çıktı. Dolayısıyla Global(127), bu bağımsız GT'nin tanımı değildir; aralarındaki fark yalnızca sınır rasterizasyonundaki 42 pikseldir. Bu sayımlar `results/gt_mask_comparison.csv` içinde saklanır.

`low_contrast_hard` sahnesinde belge/masa düzeyleri 215/205; ölçülen paper-side minus desk-side sınır farkı 10 gri seviye oldu. Noise'lu varyant ve pipeline shadow/noise sonuçları da ilgili CSV'lerde seed/parametreleriyle saklanır. Deney tabloları CSV dosyalarından kodla üretilir; başarısız tespit kayıtları atılmaz.

## Sınırlar ve sonraki aşama

Klasik kontur yaklaşımı düşük kontrast, ters polarite, kadraj dışı belge ve karmaşık sahnelerde başarısız olabilir; sonuçlar her görsel için garanti edilmez. UI'da referans görsel yoksa PSNR/SSIM üretilmez ve kalite karşılaştırması “referans yok” olarak belirtilir.

OCR kısıtları: Tesseract çıktısı dil verilerine, yazı tipine ve görüntü kalitesine bağlıdır; sentetik CER/WER gerçek fotoğraf performansı olarak yorumlanmamalıdır. Tesseract yoksa metin metrikleri hesaplanmaz. Laplacian MAD gürültü tahmini metin/kenar içeren görüntülerde gerçek sensör gürültüsünü yüksek tahmin edebilir. Yön düzeltmede önce OSD denenir; OSD çalışmazsa dört yön adayı OCR güveniyle sınanır, fakat kısa metin veya eksik OSD verisi belirsizlik bırakabilir. CER/WER yalnızca eşleşen `.txt` ground-truth dosyası bulunduğunda hesaplanır.

## Ölçüm kısıtları ve doğrulama notları

- Global(127), sentetik belgeyle aynı geometrik tariften bağımsız üretilen LINE_8 GT maskesinin tanımı değildir; bu örnekte iki foreground arasında 42 piksel fark ölçülmüştür. Sonuçlar `results/gt_mask_comparison.csv` içindedir.
- Sentetik benchmark sınırlı, kontrollü arka plan ve gölge dağılımı kullanır; yüksek tekrar başarısı gerçek fotoğraflara genellenebilirlik kanıtı değildir.
- Düz zeminli kontrollü gri-fark taramasında Canny başarı eşiği fixed için 60, Otsu türevi için 40, auto_canny için 80 gri seviye olarak gözlendi (her hücrede 5 seed; başarı ayrıca köşe oranı ve IoU ile tanımlanır). Gürültü sigma 10 sonuçları aynı eğri CSV'sinde ayrı satırlardır; bu sınırlar evrensel değildir.
- auto_canny açık/düz zeminde düşük kontrastlı kenarı yeterli eşik aşımına getirmeyebilir: kâğıt/masa 235/205 olan low_contrast_bg sahnesinde 0/5 başarı ölçülmüştür. Bu gözlem kontrollü sentetik sahneye özgüdür; otomatik başarı varsayılmaz.
- Clutter sahnesinde belge alanı 395,200 px, dış dikdörtgen alanı 501,600 px'tir. Canny adayları alan filtresinde elenir; threshold ölçümünde seçilen aday dış dikdörtgendir (CSV'de belge IoU ve clutter IoU ayrı). `make_scene`'in önceki sürümünden ölçüme etkili fark, perspektif warp dışındaki siyah dolgunun `BORDER_REPLICATE` ile değiştirilmesidir; rectangle koordinatı ve kalınlığı değişmemiştir.
- Güçlü perspektif F1 ölçümündeki önceki ~0.09 sonucu, corner ordering'in üstteki ilk noktayı TL saymasıyla genişlik/yüksekliğin yer değiştirmesiyle tutarlıydı: çıktı aspect oranı 1.3466 iken kaynak belge 0.75'ti. Köşe başlangıcı düzeltildikten sonra GT aspect 0.7426, tespit aspect yaklaşık 0.7405–0.7416; yeni homografik GT karşılaştırmasında Otsu F1 ortalaması 0.68 (3 seed) oldu. Bu sonuç ölçüm düzeltmesi sonrası sentetik sahneye aittir.
- AppTest doğrulaması `tests/test_streamlit_app.py` içindedir; yükleme/sekme görünümü, not_found uyarısı, bozuk yüklemede st.error ve Tesseract bulunamadığında OCR sekmesinin çökmeden bilgi vermesi kapsanır. Tam doğrulama komutu `pytest`'tir. Başsız başlatma: `streamlit run app/main.py --server.headless true`.
- `PipelineConfig.detection_fallback` varsayılan olarak kapalıdır. Açıldığında Canny başarısızlığından sonra threshold denenir; görüntü sınırına yaklaşan ya da alanı görüntünün %75'ini aşan yedek aday `ok` kabul edilmez. Bu güvenlik filtresi clutter/partial-crop ölçümlerine göre sınırlanmıştır; kadrajı çok dolduran geçerli belgelerde yedeği reddedebilir.
- Fallback ölçümünde low_contrast_bg 5/5 doğru belge, low_contrast_hard 0/5 kabul (threshold tüm görüntüyü aday gösterdi), clutter 0/5 kabul (threshold dış çerçeveyi seçti), partial_crop 5/5 reddetme verdi. Dört durumda da yanlış aday sessizce `ok` yapılmadı; satırlar `results/detection_fallback_trials.csv` içindedir.
- Pipeline matrisi frontal sentetik sahnede shadow strength `{0, 0.4, 0.7, 0.9}` × noise sigma `{0, 15, 25}` ve üç seed kullanır. Her koşulun `Ok_orani` değeri ile yalnız başarılı satırlardan hesaplanan precision/recall/F1 ve auto kararları `results/pipeline_experiments_summary.csv` içindedir; rectification SSIM her koşul/seed için tek kayıttır.
- Tespit doğrulamasında skor tabanı 0.45'ten 0.67'ye alınmıştır: `noisy_shadow` sigma 40 raw deneyinde önce 5 örneğin 3'ü hatalı köşelerle `ok` dönüyordu; bu üç skor 0.517, 0.652 ve 0.583'tü. Eşik sonrası bu örnekler `low_confidence`, iki doğru aday `ok` kalır. `clutter_highcontrast` için belge/masa farkı yaklaşık 30, büyük çerçeve/masa farkı 80 gri düzeydir; büyük alan adayları `low_confidence` olarak işaretlenir. Bu alan kapısı %75–95 aralığında büyük fakat doğru belgeleri de düşük güvene alabilir; ölçüm `results/fallback_area_sweep.csv` içindedir.
- Mevcut ortamda Tesseract ikilisi PATH'te bulunmadı; `results/ocr_experiments.csv` satırları `tesseract_kurulu_değil` olarak kaydedildi ve CER/WER hesaplanmadı. `data/test` içinde gerçek fotoğraf yok; gerçek değerlendirme CSV'si yalnız başlık içeriyor.

Deneyler `scripts/run_detection_experiments.py`, `scripts/run_detection_sensitivity.py` ve `scripts/run_pipeline_experiments.py` ile yeniden üretilebilir. CSV özetleri her koşul/seed'i ve başarısız tespitleri korur; pipeline F1 ortalamasına yalnızca `Durum=ok` ve düzeltilmiş satırlar katılır, başarı oranı ayrıca verilir.
