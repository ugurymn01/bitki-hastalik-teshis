# Bitki yaprağı hastalık / zararlı / besin eksikliği teşhisi

Bitki yaprağı fotoğrafından sorunun türünü (sağlıklı, hastalık, zararlı, besin eksikliği) tahmin eden **uzman model**
sistemi. Her bitki için ayrı bir ResNet18 modeli vardır; hepsi **tek ortak kod** ve **bitki başına bir YAML** ile
eğitilir. Yeni bir bitki eklemek diğer modelleri etkilemez.

> **Durum:** Bu depo, TÜBİTAK 2209-A öğrenci projesinin (akademik, ticari olmayan) **başlangıç aşamasındaki temel şablonudur**: veri setleriyle yapılan denemeler, bunları üreten `defterler/` ve ortak eğitim kodu. Teklifteki bilgi tabanı, LLM reçete katmanı ve BLIP-2 henüz yok. ResNet18 ile CLIP karşılaştırması: [`deneyler/clip/SONUCLAR.md`](deneyler/clip/SONUCLAR.md). Defterleri çalıştırmak için ek paketler: `requirements-defterler.txt`.

> **Önce bunu okuyun:** Buradaki modeller araştırma/prototip aşamasındadır. Bir model kayıtlı ve "aktif" olsa bile
> sonuçları tek başına karar için kullanmayın. Test kümeleri küçüktür, birçok sınıf "deneysel" işaretlidir ve aşağıdaki
> tabloda her modelin sınırları yazılıdır.
> Sayıların **neden** yüksek ya da düşük olduğunu [`SONUCLARI_OKUMA_REHBERI.md`](SONUCLARI_OKUMA_REHBERI.md) anlatır.

## İçindekiler
1. [Durum: hangi bitkiler hazır?](#durum)
2. [Kurulum ve ilk komutlar](#kurulum)
3. [Klasör haritası](#klasor)
4. [Veri ve modeller (repoda yok)](#veri)
5. [Yeni bir bitki / veri seti eklemek](#yeni-veri)
6. [Çalışma kuralları](#kurallar)
7. [Daha fazla belge](#belgeler)
8. [Açık işler](#acik)

<a id="durum"></a>
## 1. Durum: hangi bitkiler hazır?

Her bitki için model, kayıt dosyasında (`model_registry.json`) üç durumdan birindedir: **aktif** (tahmin için
kullanılan), **aday** (eğitildi, sonuçlar inceleniyor), **arşiv**. **Hiçbir yeni model kendiliğinden aktif olmaz**;
terfi elle yapılır.

| Bitki (`plant_id`) | Sınıf | Fotoğraf | Test doğruluğu | Durum | Dikkat edilecekler |
|---|---|---|---|---|---|
| `asma` | 4 | 2070 | %97,8 | **aktif** | Kısayol riski yüksek (arka plan tek başına %77). Sızıntı testi temiz çıktı (aşağıya bakın). |
| `kahve` | 9 | 1785 | %85,8 | **aktif** | Kısayol riski yüksek. Etiket gürültüsü olabilir (farklı sınıfta benzer çift çok). Sızıntı testi temiz. |
| `narenciye` | 4 | 568 | %90,6 | aday | **Üretime alınmaz:** başka kaynaktan sağlıklı yaprakların ~%43'ü hastalık sanıldı (fotoğraf stiline bağımlı). |
| `domates` | 7 | 751 | %74,8 | aday | Potasyum eksikliği 0/5. Kısayol testi bu sürüm için çalıştırılmadı. |
| `patlican` | 9 | 683 | %65,4 | aday | Kısayol riski yüksek. `fb`, `jas` deneysel. |
| `kis_kabagi` | 7 | 997 | %61,7 | aday | Yapraklar birbirine çok benziyor. |
| `kudret_nari` | 9 | 783 | %58,6 | aday | Beş sınıf deneysel. |
| `lif_kabagi` | 7 | 430 | %60,9 | aday | Dört sınıf deneysel. |
| `yilan_kabagi` | 5 | 456 | %66,2 | aday | Kısayol riski yüksek (%54). Sağlıklı yaprak neredeyse hiç tanınmıyor (1/9). |
| `su_kabagi` | 9 | 343 | %53,1 | aday | Sınıf başına 3–6 test fotoğrafı; sekiz sınıf deneysel. |
| `salatalik` | 4 | 249 | %69,4 | aday | Kısayol riski yüksek (%50). Küçük test (36). |
| `domates_hastalik` | 6 | 622 | %80,4 | aday | Hastalık verisi (Mendeley Taiwan). Sağlıklı/hastalık ayrımı %100, tür %76; gri leke %50. Kısayol riski orta (arka plan %41). |
| `mango` | 8 | 4000 | %99,3 (aynı oturumlar) / **%42,8 (yeni günler)** | aday | **Üretime alınmaz.** Kısayol riski yüksek: her sınıf başka günlerde çekilmiş. Gün bazlı doğrulamada is küfü %0,5, külleme %43 (aşağıya bakın). Cutting weevil yalnız 105 bağımsız grup. |
| `zeytin` | 3 | 3398 | %90,6 | aday | Demo amaçlı. Kısayol riski yüksek; sınıfın az görülen kaynaklarında doğruluk düşüyor (%43-81). Etiket gürültüsü olabilir (70 farklı etiketli yakın çift). |
| `cilek` | 7 | 2489 | %96,0 | aday | Demo amaçlı. **Sağlıklı sınıf yok**; sınıfların bir kısmı meyve/çiçek hastalığı. EXIF'siz fotoğraflarda doğruluk %83 (EXIF'li %98). Antraknoz meyve çürüklüğü testte 14 foto. |
| `cay` | 7 | 5276 | **%78,8** (CLIP ile %82,7) | aday | Kısayol riski düşük. Fotoğraflar beyaz arka planlı; gerçek tarla görüntüsünde doğruluk bilinmiyor. Rastgele bölme %86,0 verdi (`cay_rastgele`, kullanılmaz): ~7 puan sızıntı şişmesi. |
| `patates` | 7 | 3062 | **%69,4** (CLIP ile de %69,4) | aday | Tarla koşulları, sınıflar neden kategorisi. Tam teşhis için değil ön eleme için: 428 sorunlu yapraktan 17'si sağlıklı sanıldı. Phytophthora %38, zararlı %60, virüs %61; %70 eşikte otomatik karar %77,9 doğru (güvenilir değil). Nematod 10 test foto: deneysel. |
| `elma` | 3 | 6100 | **%92,5** (CLIP ile %93,7) (sahne bazlı %96,6, 59 sahne) | aday | Yaklaşık 320 bağımsız sahneye dayanıyor (6100 görüntünün çoğu türev); yazarların hazır bölmesi %98,4 sızdırdığı için kullanılmadı. Alternarya yaprak lekesinde %82: küçük veya siyah lekeyi sağlıklı sanıyor (hata 7 sahnede toplanıyor). Mozaik/healthy arka planla %87 ayrışıyor. Güven eşiği hata yakalamıyor. |
| `papaya` | 8 | 3505 | **%76,0** (CLIP ile %74,9) (sahne bazlı %76,6, 226 sahne) | aday | Beyaz arka planlı izole yapraklar. Sağlıklı yaprakların yarısı hasta sanılıyor (yanlış alarm); hasta yaprağın sağlıklı sanılması %3,9. Hastalık türü sık karışıyor (tür düzeyi %95, tam sınıf %84). Antraknoz (7 sahne) ve mealybug (11 sahne) deneysel. İndirilen "ham" paketin %56'sı artırma ürünü çıktı; farklı sınıflarda birebir aynı 50 dosya var (121 görüntü çıkarıldı). Güven değeri bilgi taşıyor (%70 eşikte %86,5). |

Sebze satırları (`domates` … `salatalik`) **OLID I** veri setindendir; `domates_hastalik` ise OLID'den bağımsız, Mendeley Taiwan veri setindendir (hastalık sınıfları; `domates` ise besin eksikliği). `mango` ise MangoLeafBD, `zeytin`, `cilek` ve `cay` ise Kaggle, `patates` ise Mendeley Data veri setlerindendir. Bu sayılar, aynı yaprağın tekrar çekimleri
eğitim/test arasında paylaşılmasın diye grup tabanlı bölmeyle ölçülmüştür; bu yüzden eski, sızıntılı çalışmalara göre
düşük ama daha gerçekçidir.

**Sayıları okurken:**
- Test kümelerinde sınıf başına çoğu zaman 3–15 fotoğraf vardır. "%100" ya da "%0" tesadüf olabilir. Her
  değerlendirme raporunda %95 güven aralığı ve sınıf bazlı destek sayısı bulunur; onlara bakın.
- **Deneysel** sınıf: test kümesinde 10'dan az fotoğrafı olduğu için güvenilir ölçülemeyen sınıf. Model bunu tahmin
  ederse sonuç otomatik verilmez, "incelemeye yönlendirildi" olur.
- **Kısayol riski:** Yalnızca fotoğrafın köşelerine (arka plan) bakan basit bir program sınıfları şansın çok üstünde
  ayırabiliyorsa, model yaprak yerine çekim koşulunu öğrenmiş olabilir. Risk yüksekse sonuca temkinle yaklaşın.

### Mango: yüksek doğruluk gerçek mi? (gün bazlı doğrulama)
`mango` testte %99,3 çıktı, ama bu veri setinde **her sınıf başka günlerde çekilmiş** (sağlıklı yaprakların hepsi 31 Aralık 2021'de) ve
test fotoğraflarının %94'ü eğitimdekilerle aynı saat içinde çekilmiş. Model yaprak yerine günün ışığını/zeminini öğrenmiş olabilir.
Bunu ölçmek için çok günlü sınıflarda bir günü eğitimden tamamen çıkarıp yalnızca teste koyduk (`deneyler/mango_gun/`):

| Sınıf | Modelin hiç görmediği gün | Doğru |
|---|---|---|
| Antraknoz | 8 Ekim | 46/46 (%100) |
| Die back | 27–28 Ekim | 110/112 (%98) |
| Külleme | 9 Kasım | 76/178 (%43) |
| Is küfü | 11–12 Aralık | 1/209 (%0,5) |

Toplam %42,8. **Ders:** Bir sınıf tek bir oturumda çekilmişse yüksek test doğruluğuna güvenmeyin; mümkünse gün/oturum bazlı
doğrulama yapın. Sınırlama: başarısızlık hem çekim koşulundan hem de azınlık günlerindeki farklı görünümden (hastalık evresi)
gelebilir, ikisi ayrıştırılamadı. Ayrıca Kaggle'daki %97–98 sonuçların sızıntıdan geldiğini **düşünmüştük, ama kopyaları
ayırınca da %99,3 çıktı**: o sayılar kopya yüzünden şişmiş görünmüyor, asıl risk çekim oturumudur.

### Ders: rastgele bölme sonucu şişirir
Aynı yaprağın (ya da aynı sahnenin) birden çok fotoğrafı hem eğitime hem teste düşerse model ezberden bilir. Çay verisinde rastgele bölme %86,0, gruplu bölme %78,8 verdi: yaklaşık 7 puan şişme. Elma verisinde yazarların hazır bölmesi %98,4 sızdırıyordu ve 6.100 fotoğraf yaklaşık 320 bağımsız sahneye indi; papaya paketinin %56'sı artırma ürünüydü. Bu yüzden bütün bitkilerde önce benzer görüntüler gruplanır, sonra gruplar bölünür (`YENI_VERI_RECETESI.md`).

### Asma ve kahve neden şüpheli görünüp temiz çıktı?
Veri kontrolü bu ikisinde eğitim ve test arasında benzer fotoğraf çiftleri bulmuştu. Eski modelin test tahminlerini
"eğitimdeki bir fotoğrafa çok benzeyen" ve "benzemeyen" test fotoğrafları diye ikiye böldük: doğruluk iki grupta da aynı
kaldı (asma %100 / %97,4; kahve %84,1 / %86,3). Yani sızıntı bu iki modelin doğruluğunu şişirmiyor. Not: bu test yalnızca
hash benzerliğine bakar; çevrilmiş/döndürülmüş kopyaları yakalamaz.

<a id="kurulum"></a>
## 2. Kurulum ve ilk komutlar

Gereksinimler: Python (geliştirme ve testler 3.13 ile yapıldı), tercihen CUDA'lı bir GPU (CPU ile de çalışır, yavaş).

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows. Linux/Mac: source .venv/bin/activate
pip install -r requirements-training.txt
# Torch/torchvision için CUDA'lı sürümü kendi GPU'nuza göre https://pytorch.org adresinden kurun.
python -m pytest tests -q             # 152 test geçmeli
```

Komutlar proje klasöründen çalıştırılır. `python -m src.<modül>` ve `python src/<modül>.py` aynı işi yapar.

```bash
python -m src.registry listele                                   # hangi model hangi durumda
python -m src.train --config configs/<bitki>.yaml --veri-kontrol # eğitmeden önce veri güvenlik kontrolü
python -m src.train --config configs/<bitki>.yaml --shortcut-check
python -m src.train --config configs/<bitki>.yaml --version-tag ilk-model
python -m src.evaluate --plant <bitki> --version <sürüm>        # nihai test (test kümesi YALNIZCA burada kullanılır)
python -m src.evaluate --plant <bitki> --version <sürüm> --kategori-ozeti
python -m src.predict  --plant <bitki> --image foto.jpg          # tek fotoğraf tahmini (aktif model)
```

`<sürüm>`, eğitimin sonunda yazılan addır (örn. `v20261104-104201-ilk-model`).

### Yaprak teşhis demosunu çalıştırmak

`uygulama/demo.py`, bir web sayfası açar: bitkiyi seçin, yaprak fotoğrafını yükleyin ya da ekran görüntüsünü yapıştırın,
sonuç üç durumdan biri olur (emin / sınırda / emin değilim). Eğitim yapmaz; yalnızca hazır modelleri kullanır.
Araştırma prototipidir, sonuçlar uzmanın yerini tutmaz.

```bash
git clone <depo-adresi>
cd bitki-hastalik-teshis
python -m venv .venv
.venv\Scripts\activate                       # Windows. Linux/Mac: source .venv/bin/activate
pip install -r requirements-demo.txt         # GPU yoksa da çalışır (CPU), tahmin birkaç saniye sürebilir
```

1. Modeller repoda yok. `demo_modelleri.zip` dosyasını buradan indirin: **TODO: bulut sürücü bağlantısı**
2. Zip'i proje klasörüne açın (içinden `modeller/<bitki>/...` çıkmalı).
3. Eksik dosya var mı diye bakın: `python uygulama/demo_modelleri.py --kontrol`
4. Demoyu başlatın: `python -m streamlit run uygulama/demo.py` (tarayıcıda `http://localhost:8501` açılır).

Zip'i üretmek (modellerin bulunduğu bilgisayarda): `python uygulama/demo_modelleri.py`. Bilgi tabanı
(`bilgi_tabani/bilgi_tabani.csv`) şimdilik boştur; "Bakım önerisi" bölümü doğrulanmış satırlar eklenene kadar boş görünür.

<a id="klasor"></a>
## 3. Klasör haritası

| Yol | Ne var | Repoda mı? |
|---|---|---|
| `src/` | Ortak kod (veri hazırlama, eğitim, değerlendirme, kayıt, tahmin) | evet |
| `configs/<bitki>.yaml` | Bitkiye özgü bütün ayarlar. `configs/sablon/` yeni bitki şablonları | evet |
| `tests/` | Otomatik testler (152) | evet |
| `defterler/` | Jupyter defterleri: `01–09` ilk çalışmalar (asma, kahve), `10–16` OLID I bitkilerinin veri analizi, `17` domates hastalık (Taiwan), `18` mango (çekim zamanına dayalı ek gruplama kuralı içerir) (hepsi aynı yapıda; yeni bitki için `16_salatalik_…` kopyalanır). | evet |
| `deneyler/` | Üretim modeli olmayan denemeler (`mango_gun/`: gün bazlı doğrulama). `train_all.py` buradaki config'leri çalıştırmaz | evet |
| `uygulama/` | Yaprak teşhis demosu (Streamlit) ve demo modellerini paketleyen betik | evet |
| `bilgi_tabani/` | Bakım önerileri tablosu (şimdilik boş; içeriği kaynaklı ve elle yazılmalı) | evet |
| `model_registry.json` | Hangi model sürümü hangi durumda, hangi sonuçlarla | evet |
| `veri/islenmis/<bitki>/` | Bölme CSV'leri ve sınıf bilgisi JSON'u (küçük) | evet |
| `veri/islenmis/<bitki>/hazir_goruntuler/` | 224×224 hazır görüntüler (büyük) | **hayır** |
| `veri/ham/` | İndirilen ham veri setleri | **hayır** |
| `veri_bolumleri/` | Asma'nın eğitim/doğrulama/test CSV'leri | evet |
| `raporlar/<bitki>/` | Veri kontrolü, eğitim ve test raporları (CSV/JSON/PNG) | evet |
| `modeller/` | Eğitilmiş ağırlıklar (`.pt`) | **hayır** |
| `README_EGITIM_SISTEMI.md` | Sistemin ayrıntılı teknik anlatımı | evet |
| `YENI_VERI_RECETESI.md` | Yeni veri seti için adım adım reçete | evet |

<a id="veri"></a>
## 4. Veri ve modeller (repoda yok)

Ham veri ~22 GB, modeller ~1,2 GB olduğu için GitHub'a konmaz (`.gitignore`). Bunları ortak bir yerden (bulut
sürücü) temin etmeniz ya da yeniden indirip eğitmeniz gerekir.

**Veri kaynakları:**

| Veri | Nereye konur | Kaynak |
|---|---|---|
| OLID I (sebze yaprakları: domates, patlıcan, kabaklar, salatalık) | `veri/ham/sebze_verisi/<bitki>__<SINIF>/` | Orka ve ark., Zenodo, "OLID I: An Open Leaf Image Dataset of Bangladesh's Major Crops", DOI 10.5281/zenodo.8105154 (Sürüm 1.1.0), https://zenodo.org/record/8105154, lisans CC BY 4.0 (Zenodo sayfasından teyit edildi, 16 Kasım 2026); makale: DOI 10.3389/fpls.2023.1251888; TODO: indirme tarihi |
| Domates hastalık (Taiwan) | `veri/ham/domates_hastalik/<sınıf>/` (arşivden yalnızca 622 orijinal foto; augmentation kopyaları kullanılmadı) | Mendeley Data, "Dataset of Tomato Leaves", Huang & Chang, DOI 10.17632/ngdgg79rzb.1, https://data.mendeley.com/datasets/ngdgg79rzb/1, lisans CC BY 4.0, indirme 4 Kasım 2026 |
| Mango (MangoLeafBD) | `veri/ham/mango/<sınıf>/` (4000 foto, 8 sınıf x 500; yarıya yakını aynı yaprağın yakınlaştırılmış/döndürülmüş kopyası) | Ali ve ark., Mendeley Data "MangoLeafBD Dataset", DOI 10.17632/hxsnvwty3r.1, https://data.mendeley.com/datasets/hxsnvwty3r/1, **lisans CC BY-NC 3.0 (ticari kullanım yasak; akademik/araştırma kullanımı serbest)**; Kaggle kopyası (warcoder) CC BY 4.0 yazıyor ama asıl kaynağın lisansı geçerli sayılmalı; indirme 4 Kasım 2026 |
| Zeytin (Kaggle Olive Leaf Image Dataset, habibulbasher01644) | `veri/ham/zeytin/{train,test}/<sınıf>/` (biz train+test'i birleştirip `veri/ham/zeytin_birlesik/` altına kopyaladık) | https://www.kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset; TODO: lisans, asıl kaynak; indirme 4 Kasım 2026 |
| Çilek (Kaggle Strawberry Disease Detection Dataset, usmanafzaal; Afzaal ve ark., Sensors 2021, 21, 6565) | `veri/ham/çilek/{train,val,test}/` (fotoğraf + çokgen JSON); biz tek etiketli 2.491 fotoğrafı `veri/ham/cilek_birlesik/` altına kopyaladık; `Test Disease Severity Level` klasörü test'in kopyası, kullanılmadı | https://www.kaggle.com/datasets/usmanafzaal/strawberry-disease-detection-dataset; fotoğraf kaynak kredileri `veri/ham/çilek/Dataset.txt` içinde (Bugwood, üniversiteler, PaDIL vb.); TODO: lisans; indirme 4 Kasım 2026 |
| Çay (Kaggle teaLeafBD) | `veri/ham/cay_birlesik/` | teaLeafBD (Alam ve ark., Data in Brief, 2025), Mendeley Data, DOI 10.17632/744vznw5k2.4, https://data.mendeley.com/datasets/744vznw5k2, lisans CC BY 4.0 (Mendeley sayfasından teyit edildi, 16 Kasım 2026); biz Kaggle kopyasından indirdik, TODO: Kaggle bağlantısı ve kopyanın Mendeley ile aynı olduğu; indirme 4 Kasım 2026 |
| Patates (tarla koşulları) | `veri/ham/patates/<sınıf>/` (3076 foto, 7 sınıf; 14'ü iki klasörde çelişkili olduğu için bölmeden çıkarıldı) | Shabrina ve ark., Mendeley Data, DOI 10.17632/ptz377bwb8.1, https://data.mendeley.com/datasets/ptz377bwb8/1, lisans CC BY 4.0, indirme 5 Kasım 2026 |
| Elma (Alternarya, mozaik, sağlıklı) | `veri/ham/elma/{Train_Set,Test_Set}/<sınıf>/` (6100 görüntü, çoğu türev; hazır bölme kullanılmadı, sahne bazlı yeniden bölündü) | Yatoo ve Sharma, Mendeley Data, DOI 10.17632/9m2dcb5mmr.3 (Sürüm 3), https://data.mendeley.com/datasets/9m2dcb5mmr/3, lisans CC BY 4.0 (Mendeley sayfasından teyit edildi, 16 Kasım 2026), indirme 10 Kasım 2026 |
| Papaya (8 sınıf: antraknoz, bakteriyel leke, curl, sağlıklı, mealybug, mite, mozaik, ringspot) | `veri/ham/papaya/<sınıf>/` (3626 dosya; 121'i etiket çelişkisi olduğu için bölmeden çıkarıldı; 2038'i adından artırma ürünü, orijinaliyle aynı gruba konuldu) | Banna, Hossain ve Mojumdar, Mendeley Data, DOI 10.17632/3kwgxg4stb.1, https://data.mendeley.com/datasets/3kwgxg4stb/1, lisans CC BY 4.0 (sayfada yazıyor), indirme 12 Kasım 2026; sayfa 18.130 artırılmış görüntü de listeliyor, onları KULLANMADIK |
| Asma | `veri/ham/asma_verisi/<sınıf>/` | TODO |
| Kahve | `veri/ham/kahve/` | Roboflow: "Nutrient Deficiency coffee Leaf – v1" (20 Ekim 2026'da dışa aktarılmış); TODO: lisans |
| Narenciye | `veri/ham/narenciye/<sınıf>/` | TODO |

Veri kaynağı ve lisansı belli olmayan veriyi kullanmayın; `YENI_VERI_RECETESI.md` Adım 0 bunu şart koşar.

**Modeller:** Eğitilmiş bir `.pt` dosyasını `model_registry.json` içindeki `model_path` yoluna koyarsanız
`predict` çalışır. Yoksa veriyi yerleştirip yukarıdaki `train` komutuyla yeniden eğitebilirsiniz (GPU ile bitki başına
birkaç dakika).

<a id="yeni-veri"></a>
## 5. Yeni bir bitki / veri seti eklemek

Kısa özet (tamamı `YENI_VERI_RECETESI.md` içindedir):

1. Ham veriyi `veri/ham/...` altına koyun; kaynağı ve lisansı not edin.
2. `defterler/16_salatalik_veri_analizi.ipynb` defterini kopyalayın (örn. `17_<bitki>_veri_analizi.ipynb`).
   İlk hücrede bitki, klasör ve önek; sınıf hücresinde Türkçe adlar ve kategoriler değişir.
3. Defteri baştan sona çalıştırın. Defter kopya fotoğrafları bulur, benzerlik eşiğini kalibre ettirir (bant resimlerine
   **gözle bakın**), kısayol testini yapar, grup tabanlı bölmeyi üretir.
4. Karar hücresine (eşikler, deneysel sınıflar) kararları yazıp `YAZ = True` yapın; defter bölme CSV'sini, sınıf JSON'unu ve
   `configs/<bitki>.yaml` dosyasını yazar. Var olan hiçbir dosyanın üzerine yazılmaz.
5. `--veri-kontrol` → `--shortcut-check` → eğitim → test → sonuçlara göre `registry` ile aday/aktif kararı.

<a id="kurallar"></a>
## 6. Çalışma kuralları

1. **Ham fotoğraflara dokunulmaz**, hiçbir şey silinmez, var olan dosyaların üzerine yazılmaz (yeni bölme için
   `_v2` gibi yeni ek).
2. **Test kümesine bir kez bakılır.** Sonuca göre ayar değiştirip tekrar bakılırsa test bağımsız olmaktan çıkar
   (`evaluate` bunu `--yeniden-degerlendir` ister).
3. **Hiçbir model kendiliğinden aktif olmaz.** Terfiden önce sonuçlar, güven aralığı, kısayol riski ve (varsa) dış
   doğrulama incelenir.
4. **Yüksek doğruluğa güvenmeden önce şunu sorun:** model hastalığı mı öğrendi, çekim koşulunu mu? Aynı yaprağın tekrar
   çekimleri eğitim ve teste dağıldıysa sonuç şişer. Bu yüzden bölme hep **gruplara göre** yapılır.
5. **Eşikler veri setine özgüdür.** Benzerlik eşiğini bir bitkiden diğerine kopyalamayın; her bitkide kalibre edin.
6. Küçük sınıfları (testte 10'dan az fotoğraf) "deneysel" işaretleyin.

<a id="belgeler"></a>
## 7. Daha fazla belge
- [`SONUCLARI_OKUMA_REHBERI.md`](SONUCLARI_OKUMA_REHBERI.md): **doğruluk neden yüksek/düşük çıktı**, her veri setinin yorumu, "neden ayrıca etiketleme yapmadık" gibi sık sorulan sorular. Sayılara bakmadan önce okuyun.
- [`README_EGITIM_SISTEMI.md`](README_EGITIM_SISTEMI.md): mimari, veri güvenliği kontrolleri, sürümleme, raporlar, öğrenilen dersler.
- [`YENI_VERI_RECETESI.md`](YENI_VERI_RECETESI.md): yeni veri seti için adım adım reçete ve kontrol listesi.
- `veri/router/README_ROUTER_VERISI.md`: bitki türü yönlendiricisi için veri kuralları.

<a id="acik"></a>
## 8. Açık işler
- Bitki türü **yönlendirici (router)**: "bilinmeyen/yaprak olmayan" fotoğraf verisi toplanana kadar kapalı.
- Çoklu etiket denemesi (aynı yaprakta iki sorun).
- Dış doğrulama verisi (farklı kaynak/koşul) ve "veri sürümü ekleme" akışı.
- Fotoğraf yükleme paneli.
- OLID I modellerinde test kümeleri küçük; daha fazla ve daha çeşitli veri en kalıcı iyileştirmedir.
- Veri kaynağı/lisans bilgilerinin (yukarıdaki TODO'lar) tamamlanması.
