# Ortak uzman model eğitim sistemi

> Projeye ilk kez bakıyorsanız önce [`README.md`](README.md) dosyasını okuyun (durum tablosu, kurulum, klasör haritası).
> Bu sayfa sistemin teknik ayrıntısıdır. Komutlar `python src/<modül>.py` biçiminde yazılmıştır; `python -m src.<modül>`
> aynı işi yapar.

Her bitki için ayrı notebook/kod yazmak yerine **tek bir ortak kod** ve **bitki başına bir YAML** kullanılır.
Uzman modeller birbirinden bağımsızdır: yeni bir bitki eklemek diğer bitkilerin modellerini yeniden eğitmez.

```
python src/prepare_dataset.py --plant X --step ...      # yeni veriyi hazırla/böl (aşağıdaki iş akışı)
python src/train.py --config configs/X.yaml --veri-kontrol   # eğitmeden veri güvenliği kontrolü
python src/train.py --config configs/X.yaml --shortcut-check # kısayol testi: yalnızca arka plana bakarak sınıf ayrılıyor mu?
python src/train.py --config configs/X.yaml                  # eğit (yeni sürüm, registry'ye "aday")
python src/evaluate.py --plant X --version V                 # nihai test (test kümesi YALNIZCA burada kullanılır)
python src/evaluate.py --plant X --version V --dis-dogrulama # dış doğrulama (yalnızca raporlanır)
python src/registry.py listele | aktif-yap | durum           # model durumları
python src/predict.py --plant X --image foto.jpg             # tahmin (aktif model)
python src/train_all.py --dry-run                            # toplu eğitim planı
python -m pytest tests -q                                    # 152 test
```
Kurulum: `pip install -r requirements-training.txt`

## Yeni veri setiyle çalışma: doğru iş akışı

Bu akış narenciye çalışmasında öğrenilenlere dayanır (aşağıda "Öğrenilen dersler"). Sıra önemlidir.

1. **Ham veriyi koy:** `veri/ham/<bitki>/<sınıf klasörleri>/`. Sınıf bilgisi: `veri/islenmis/<bitki>/<bitki>_sinif_bilgileri.json`
   (`sinif_listesi`, `sinif_indeksleri`, `turkce_sinif_adlari`).
2. **Envanter ve doğrulama:** `prepare_dataset.py --plant X --step inventory | validate | exact-duplicates | class-style`.
   Sınıfların farklı kaynaktan/biçimden (boyut, JPG/PNG) gelip gelmediğine bakın: model sınıfı değil kaynağı öğrenebilir.
3. **Benzerlik/gömme kalibrasyonu:** `--step embedding-calibration`. Önizlemeye bakıp aynı-nesne çiftleri ile farklı-nesne
   çiftlerinin hangi kosinüs aralığında ayrıştığını görün. **Gömme eşiği veri setine bağlıdır** (narenciye 0.93; asma/kahvede
   aynı eşik neredeyse her çifti birleştirir). Emin değilseniz eşik vermeyin (0 = yalnızca hash).
4. **Bölme taslağı:** `--step split-plan --exclude-class ...`, sonra `--step export-split --suffix _v1 --embedding-threshold 0.93`.
   - Aynı sınıftaki yakın görüntüler (dHash≤8 ve pHash≤12, **veya** gömme kosinüsü ≥ eşik) tek grupta birleşir; gruplar bölünmez.
   - Aynı nesnenin **farklı sınıflarda** göründüğü çiftler (etiket çelişkisi) birleştirilmez, raporlanır;
     `--exclude-label-conflicts` ile bölmeden çıkarılabilir (hangi etiketin doğru olduğunu siz belirlemelisiniz).
   - Yazmadan önce görüntüler yeniden hash'lenerek **bağımsız sızıntı kontrolü** yapılır; kalan yakın çift varsa dışa aktarma reddedilir.
     Dev bir grup (bir sınıfın %10'undan büyük) oluşursa da reddedilir (eşik fazla gevşek).
   - Mevcut CSV'nin üstüne yazılmaz; yeni bölme için `--suffix _v2`. Yollar proje köküne göre göreli yazılır.
5. **Dış doğrulama kümesi (isteğe bağlı):** `--step export-external --main-suffix _v1`. Ana bölmede olmayan (farklı biçim/kaynak)
   görüntülerden üretilir. Dengesizse veya sınıf eksikse uyarı verir; bu küme **model/eşik seçiminde kullanılmaz**.
6. **YAML:** `configs/narenciye.yaml` iyi bir şablondur (`split_csv`, `near_duplicate_*`, `external_validation_csv`).
7. `train.py --veri-kontrol` → uyarıları okuyun → `train.py` → `evaluate.py` → `evaluate.py --dis-dogrulama`.
8. Sonuçları (güven aralığı, sınıf bazlı destek, dış doğrulama) inceledikten **sonra** `registry.py aktif-yap` ile terfi ettirin.

## Mimari

| Dosya | Sorumluluk |
|---|---|
| `configs/<bitki>.yaml` | Bitkiye özgü bütün ayarlar |
| `src/config.py` | YAML okuma/doğrulama (bilinmeyen anahtar, yanlış değer hata verir), sınıf bilgisi |
| `src/datasets.py` | Bölüm tablosu, yol çözümleme (göreli/taşınmış yollar), **veri güvenliği kontrolleri**, Dataset |
| `src/benzerlik.py` | dHash/pHash + ImageNet gömme ile yakın görüntü tespiti (bölme öncesi ve sonrası ortak) |
| `src/prepare_dataset.py` | Yeni veri hazırlama: envanter, tekrar tespiti, kalibrasyon, bölme, dış doğrulama dışa aktarma |
| `src/preprocessing.py` | Yaprak kırpma, kareye tamamlama, 224×224, artırmalar; **içerik tabanlı hazır görüntü adları + örnek doğrulama** |
| `src/models.py` | ResNet18/34/50, aşama dondurma, sürümlü checkpoint |
| `src/training.py` | İki aşamalı eğitim, early stopping, eşik seçimi (yalnız doğrulama), registry kaydı |
| `src/evaluation.py` | Çıkarım, eşik tablosu, Wilson güven aralığı, grup bazlı ve sınıf bazlı doğruluk |
| `src/evaluate.py` | Nihai test ve dış doğrulama |
| `src/reporting.py` | CSV/JSON/PNG raporları |
| `src/registry.py` + `model_registry.json` | Model kaydı: `aktif` / `aday` / `arsiv` |
| `src/predict.py`, `src/router.py`, `src/train_all.py`, `src/hatalar.py` | Tahmin, bitki türü yönlendirici (kapalı), toplu eğitim, hatalar |

### Veri güvenliği (her eğitimden önce)
Eksik sütun · beklenmeyen/boş bölüm · etiket aralığı · boş/bozuk yol · eksik dosya · eğitimde hiç örneği olmayan sınıf ·
**aynı benzerlik grubunun birden fazla bölüme dağılması** (eğitim durur) · aynı dosya yolunun iki bölümde olması ·
**bağımsız yakın-komşu kontrolü**: CSV'deki gruplara güvenmeden görüntüler yeniden karşılaştırılır
(`near_duplicate_policy: warn | error | off`; `error` eğitimi durdurur). Rapor: `02_yakin_komsu_kontrolu.csv`.
Her batch'te etiket aralığı CUDA'ya gönderilmeden önce, model çıktı boyutu her adımda doğrulanır.

### Hazır görüntüler
Hazır 224×224 görüntülerin adı **ham dosyanın kimliğinden** türetilir (satır sırasından değil); farklı bölme tabloları aynı klasörü
güvenle paylaşır. Her çalıştırmada rastgele örnekler ham hallerinden yeniden üretilip karşılaştırılır; yanlış/eski dosya
bulunursa durur. Ön işleme veya `image_size` değişirse `prepared_image_directory` için yeni klasör gerekir.
(Eski `*_model_girdileri.csv` yalnızca ham yollarla birebir eşleşiyorsa kullanılır; kahve bunu kullanır.)

### Sürümleme ve registry
- Yeni modeller `modeller/<bitki>/<mimari>_<bitki>_v<zaman>[-etiket]_ince_ayar.pt`; raporlar `raporlar/<bitki>/<sürüm>/`. Hiçbir şeyin üzerine yazılmaz.
- **Hiçbir yeni model (bitkinin ilk modeli dahil) kendiliğinden aktif olmaz.** Sonuçları inceleyip `aktif-yap` ile terfi ettirin.
  Aktif model yokken `predict`, `--version` ister.
- Kayıt ek alanları: `data_info` (eğitimde kullanılan bölme dosyası + SHA256 + bölüm sayıları + yakın komşu özeti),
  `validation_samples`, `confidence_threshold_note`, `test_accuracy_ci95`, `external_validation`.
- `evaluate`, modelin **eğitildiği bölme dosyasıyla** değerlendirir; dosya sonradan değişmişse (SHA256) durur.
  Test sonucu zaten kayıtlıysa `--yeniden-degerlendir` gerekir (test kümesine tekrar tekrar bakmamak için).

### Raporlar
Eğitim: `01_…` veri, `02_…` bölme/sızıntı/yakın komşu, `03_…` eğitim geçmişi ve doğrulama eşik tablosu (Wilson alt sınırı dahil).
Test: `04_…` sonuçlar, performans özeti (**%95 güven aralığı**), karışıklık matrisi, **sınıf bazlı sonuçlar (destek <20 uyarısı)**,
yüksek güvenli yanlışlar. Dış doğrulama: `05_…` (eğitime yakın görüntüler ayrıca işaretlenir ve “temiz” sonuç ayrı verilir).

### Analiz defteri (eski defterlerin tarzında)
`defterler/10_…` ile `16_…` arasındaki defterler (patlıcan, kış kabağı, kudret narı, lif kabağı, yılan kabağı, su kabağı, salatalık;
domates komut satırıyla hazırlandı) aynı şablondan üretilmiştir: `06_kahve_veri_analizi.ipynb` ile aynı tarzda, her adımın kodu hücrede açıktır
(sayım, bozuk dosya kontrolü, örnek görüntüler, SHA-256 kopyaları, dHash/pHash, gömme benzerliği, gruplama, gruplu bölme).
Kararlar **karar hücresine** yazılır; dosyalar yalnızca `YAZ = True` yapılınca yazılır (varsayılan `False`) ve var olan
dosyaların üzerine yazılmaz. Sonunda `configs/<bitki>.yaml` taslağı ve `hazirlik:` bloğu yazılır. Başka bir bitki için defteri
kopyalayıp ilk hücredeki bitki/klasör/önek ve sınıf adları hücresini değiştirin. Eğitim ve test komut satırından çalışır.

### Hazırlık kararları (`hazirlik:` bölümü)
YAML'a isteğe bağlı `hazirlik:` bölümü yazılabilir (kaynak klasör, sınıf öneki, dosya türü/boyut süzgeci, benzerlik
eşikleri, çelişki kararı, bölme eki, notlar). `prepare_dataset.py --config configs/<bitki>.yaml` bunu okur; komuttaki
seçenekler YAML'ın üzerine geçer ve araç her ayarın nereden geldiğini yazar. Bu bölüm eğitimi etkilemez (`--changed`
hesabında dikkate alınmaz). `src/hazirlik_yaz.py`, kararları dosyadaki yorumlara dokunmadan, yalnızca işaretli bir bloğa
güvenli biçimde yazar.

### Sorun türü başlıkları (kategori)
Sınıf bilgisi JSON'una isteğe bağlı `kategoriler` bölümü eklenebilir (`saglikli`, `zararli`, `besin_eksikligi`,
`hastalik`; yazılırsa her sınıf için). Kategori modelin registry kaydına (`class_categories`) işlenir; `predict` çıktısında
"Kategori" satırı görünür ve `evaluate` raporlarına `04_kategori_bazli_sonuclar.csv` eklenir (tam sınıf doğruluğu ile
**tür doğruluğu** ayrı, %95 güven aralığıyla). Eski bir sürüm için kayıtlı test sonucundan üretmek:
`python src/evaluate.py --plant <bitki> --version <sürüm> --kategori-ozeti` (model/görüntü çalıştırılmaz).

### Az örnekli (deneysel) sınıflar
YAML'da `low_reliability_classes: [sinif_kimligi, ...]` verilirse, model bu sınıflardan birini tahmin ettiğinde karar güven
ne olursa olsun **"incelemeye yönlendirildi"** olur ve `predict` çıktısında "DENEYSEL" uyarısı görünür; değerlendirme
raporlarındaki "otomatik sonuç" sayıları da bu kurala göre hesaplanır. Liste modelin registry kaydına yazılır. Veri
çoğalınca sınıf listeden çıkarılıp model yeniden eğitilir. Varsayılan boştur (asma, kahve, narenciye etkilenmez).

## Öğrenilen dersler (narenciye çalışması)
- **Katı hash eşiği (dHash≤4, pHash≤8) aynı yaprağın tekrar çekimlerini kaçırdı.** v1 bölmesinde test görüntülerinin kabaca
  %40'ının eğitimde aynı yaprağın bir çekimi vardı; %94,3 olan test doğruluğu temiz bölmede **%90,6** (aralık %82,5–%95,2) çıktı.
- Hash + ImageNet gömme birleşimi bunu yakalar, ama gömme eşiği veri setine özeldir ve **gözle doğrulanmalıdır**.
- Aynı yaprak iki sınıf klasöründe görünebilir (siyah leke/yeşillenme): etiket çelişkisi, bölmeden önce temizlenmelidir.
- **Dış doğrulama farkı ortaya çıkardı:** başka kaynaktan gelen sağlıklı yaprakların yalnızca %56,8'i doğru tanındı.
  Aynı kaynak tarzıyla eğitilen model fotoğraf stiline bağımlı olabilir. Yalnızca aynı kaynaktan test etmek bunu göstermez.
- Hazır görüntüleri satır sırasına göre adlandırmak, farklı bölmeler aynı klasörü paylaşınca **sessizce yanlış görüntü**
  eşleşmesine yol açtı (test %7 çıktı). Artık içerik tabanlı ad + örnek doğrulama var.
- Küçük kümelerde (doğrulama N<300) güven eşiği gürültülüdür; raporda ve registry'de uyarı olarak tutulur.

## Öğrenilen dersler (OLID I: sekiz sebze bitkisi)
- **Gömme (embedding) eşiği her bitkide ayrı kalibre edilir.** Seçilen değerler: kış kabağı 0.98, kudret narı 0.98, lif kabağı 0.98,
  patlıcan 0.97, yılan kabağı 0.97, salatalık 0.965, su kabağı 0.96. Aynı yaprağın dönmüş/yan çekilmiş kopyaları çoğu zaman
  0.95–0.98 aralığındadır; 0.97 hepsinde yetmez. Seçim: kalibrasyon tablosunda en büyük grup küçük kalsın ve bant resimlerinde
  gerçek tekrarlar yakalansın. Salatalıkta 0.96 "11/89'luk dev grup" hatası verdi, 0.965 çalıştı.
- **Dev grup koruması hata değil uyarıdır:** bir sınıfın %10'undan büyük grup oluşursa dışa aktarma durur, eşiği sıkılaştırın.
- **Etiket çelişkisi için ayrı, daha katı eşik** (`CELISME_GOMME_ESIGI`, varsayılan 0.98; defterin karar hücresinde): iki sınıfta
  görünen aynı yaprağı bulmak için. Bu değer `hazirlik:` bloğuna yazılmaz, yalnızca defterde geçerlidir. Çoğu bitkide çelişkiler
  zaten birebir aynı dosyalardır (örn. su kabağında `JAS` ve `JAS_MIT` klasöründe aynı fotoğraf).
- **Siyah/düz arka plan (OLID) hash eşiğini katı tutmayı gerektirir** (dHash 2, pHash 4); normal arka planda 8/12 kullanılır.
- **Deneysel sınıf kuralı:** testte yaklaşık 10'dan az fotoğrafı olan sınıf `low_reliability_classes` listesine yazılır
  (ör. su kabağında n_k dışındaki sekiz sınıf). Sınıf başına 3–6 test fotoğrafıyla "%100" veya "%0" tesadüf olabilir.
- **Kısayol testi her bitkide ilk adımdadır.** Risk yüksek çıkanlar: patlıcan, yılan kabağı (%54), salatalık (%50), asma, kahve.
  Risk yüksekse iyi bir test sonucu çekim koşulundan gelmiş olabilir; küçük test kümesiyle birleşince "umut verici" demek
  "başardı" demekten doğrudur.
- **Genel olarak OLID I sonuçları %53–75 aralığındadır**, eski asma/kahve/narenciye sonuçlarından düşüktür. Nedenleri: OLID'de tek
  tek çekilmiş az sayıda yaprak, birbirine çok benzeyen sınıflar (Azot / Azot+Potasyum / Azot+Magnezyum), ve (narenciyede) grup
  tabanlı temiz bölme. Düşük sayı kötü bir iş değil; sızıntısız ve dürüst ölçümdür.
- **Tür doğruluğu tam sınıf doğruluğundan hep yüksektir** (örn. salatalık besin eksikliği: tam sınıf %68, tür %97). Model azot
  ile potasyumu karıştırsa da sorunun besin eksikliği olduğunu bulur.
- **Model seçimi doğrulama kaybına göre yapılır, doğruluğa göre değil.** Küçük doğrulama kümelerinde (39–69 fotoğraf) en iyi
  epoch bu yüzden bazen en yüksek doğruluklu epoch olmayabilir. Kural tüm bitkilerde aynıdır; test kümesi seçimde kullanılmaz.

### Eski bir modelde sızıntı etkisini ölçme (asma/kahve örneği)
Yeniden eğitmeden şu yapılabilir: modelin `04_model_test_sonuclari.csv` dosyasındaki test tahminlerini, veri kontrolünün
`02_yakin_komsu_kontrolu.csv` dosyasındaki eğitim–test benzer çiftleriyle eşleyin. Test fotoğraflarını "eğitimde yakın kopyası var"
ve "yok" diye ikiye bölüp doğruluğu karşılaştırın. Sızıntı doğruluğu şişiriyorsa "yok" grubunda belirgin düşüş görülür. Asma ve
kahvede iki grup aynı çıktı (sızıntı etkisiz). Sınır: yalnızca hash benzerliğine bakar, dönmüş/çevrilmiş kopyaları yakalamaz.

## Renk artırması ve bitkiye özgü farklar
Varsayılan eğitim artırması yalnızca `RandomHorizontalFlip`'tir; diğerleri (ColorJitter, dikey çevirme, rotasyon) yalnızca YAML'da
**açıkça** etkinleştirilirse uygulanır. `configs/asma.yaml`, notebook tarifini yeniden üretmek için hafif ColorJitter'ı bilerek açık tutar.

## Bitki türü yönlendiricisi (router) — henüz kapalı
`configs/bitki_turu.yaml` ve `src/router.py` hazır ama güvenilir `diger_bilinmiyor` verisi olmadığı için kullanılamaz: sahte veri
üretilmez, internetten veri indirilmez, hastalık etiketleri "bilinmiyor"a çevrilmez, veri hazır değilken eğitim başlamaz.
Kurallar: `veri/router/README_ROUTER_VERISI.md`. Hazır olana kadar `predict.py` için `--plant` gerekir.

## Notlar
- Mevcut notebooklar, veri, raporlar ve `.pt` dosyaları değiştirilmez; notebooklar bu altyapıya bağlı değildir.
- Yollar `pathlib` ile yönetilir; yeni CSV'lerde göreli yazılır (proje taşınabilir). `num_workers` varsayılanı 0'dır (Windows/Jupyter).
- Eski index adlı hazır görüntüler (`narenciye_0000.png` gibi) artık kullanılmaz; güvenle silinebilir.
