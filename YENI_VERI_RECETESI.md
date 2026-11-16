# Yeni veri seti için hazırlama reçetesi

Bu sayfa, yeni bir bitki/veri seti eklerken izlenecek adımları ve her adımda verilecek kararları anlatır.
Narenciye ve OLID I (sekiz sebze bitkisi) çalışmalarında öğrendiklerimize dayanır. Sırayı değiştirmeyin: her adım bir
öncekinin sonucuna bakar. Projeye yeni başlıyorsanız önce [`README.md`](README.md) dosyasını okuyun.

Komutlar proje klasöründen, `.venv\Scripts\python.exe` ile çalıştırılır. Aşağıda `<bitki>` küçük harf, rakam ve alt
çizgiden oluşan model adıdır (örn. `domates`), `<klasor>` ham veri klasörünün adıdır (örn. `sebze_verisi`).

> **Defterle çalışma (önerilen yol):** `defterler/16_salatalik_veri_analizi.ipynb`
> dosyasını (10–16 numaralı defterlerin hepsi aynı yapıdadır) kopyalayıp (örn. `17_<bitki>_veri_analizi.ipynb`) ilk hücredeki
> `BITKI`, `SINIF_ONEKI`, `GORUNEN_AD` değerlerini ve sınıf hücresindeki (`SINIF_SIRASI`, `SINIF_ADLARI`, `KATEGORILER`)
> Türkçe adları/kategorileri değiştirin; hücreleri sırayla çalıştırın. Defter aşağıdaki adımların 1-9'unu eski
> defterlerinizdeki tarzda (kod hücrede açık) yapar. Kararlar tek bir **karar hücresine** yazılır
> (`DHASH_ESIGI`, `PHASH_ESIGI`, `GOMME_ESIGI`, `CELISME_GOMME_ESIGI`, `DENEYSEL_SINIFLAR`, `CELISENLERI_CIKAR`,
> `BOLME_EKI`, `NOTLAR`); dosyalar yalnızca "Yazma anahtarı" hücresinde `YAZ = True` yapınca yazılır ve var olan
> dosyaların üzerine yazılmaz. Aşağıdaki komutlar aynı işlerin komut satırı karşılıklarıdır.
>
> **Pratik akış (OLID I'de 7 bitkide uygulandı):** (1) `YAZ = False` ile defteri baştan sona çalıştırın, çıktıları
> (kalibrasyon tablosu, bant resimleri, kısayol testi, çelişkiler, bölme) okuyun; (2) karar hücresini doldurun;
> (3) `YAZ = True` yapıp defteri yeniden çalıştırın; (4) `--veri-kontrol`, `--shortcut-check`, eğitim, test.

> **Altın kurallar**
> 1. Ham fotoğraflara dokunulmaz, hiçbir şey silinmez, mevcut dosyaların üzerine yazılmaz.
> 2. Önce `--dry-run` (prova), sonra gerçeği. `--dry-run` hiçbir dosya yazmaz.
> 3. Test kümesine **bir kez** bakılır. Sonuca göre ayar değiştirip tekrar bakılırsa test bağımsız olmaktan çıkar.
> 4. Hiçbir model kendiliğinden aktif olmaz; sonuçlar incelenip elle terfi ettirilir.
> 5. Yüksek doğruluğa güvenmeden önce şunu sorun: model hastalığı mı öğrendi, çekim koşulunu mu?

---

## Adım 0: Kaynak notu ve yerleştirme
- Verinin **nereden** geldiğini, **lisansını** ve **indirme tarihini** bir yere yazın (README'ye ya da raporlara not).
- Ham veriyi `veri/ham/<klasor>/<sınıf klasörleri>/` altına koyun. **Sınıf klasörlerinin adlarını değiştirmeyin.**
- Zip ise önce çıkarın (araç zip'in içine bakmaz). Parçalı zip'leri aynı klasöre açın.
- Bir klasörde **birden fazla bitki** varsa (örn. `tomato__N`, `eggplant__N`), her komuta `--class-prefix tomato__` ekleyin.
  Araç yalnızca o önekle başlayan sınıf klasörlerini okur.

Ortak komut başı (aşağıda `A` diye anılır):
```
python src/prepare_dataset.py --plant <bitki> --source veri/ham/<klasor> [--class-prefix <onek>]
```
**Kararlar YAML'a yazılmışsa** (bitkinin `configs/<bitki>.yaml` dosyasındaki `hazirlik:` bölümü) komut başı yalnızca
`python src/prepare_dataset.py --config configs/<bitki>.yaml` olur; kaynak, önek, benzerlik eşikleri, çelişki kararı ve
çıktı eki oradan okunur. Komuta yazdığınız seçenek YAML'ın **üzerine geçer**. Araç her çalışmada hangi ayarı nereden
aldığını ilk satırda yazar (`komut` / `YAML` / `varsayılan`).

## Adım 1: Tanıma (hiçbir şey değiştirmez, yalnızca rapor yazar)
```
A --step inventory            # kaç sınıf, kaç görüntü, hangi dosya türü
A --step validate             # bozuk dosya, boyutlar
A --step exact-duplicates     # birebir aynı dosyalar
A --step class-style          # sınıflar farklı biçim/boyutta mı?
```
Raporlar `raporlar/<bitki>/veri_hazirlama/` altına yazılır.

**Karar noktaları:**
| Ne gördünüz | Ne yapın |
|---|---|
| Sayılar kaynağın belgesiyle uyuşmuyor | Eksik indirme olabilir; devam etmeyin |
| Bozuk dosya var | Hangileri olduğunu not edin, bölmeden çıkarın |
| Aynı dosya **iki farklı sınıf klasöründe** | Etiket çelişkisi (veya çoklu etiket). Adım 6'da karar verilir |
| Sınıflar farklı dosya türü/boyutta (örn. biri PNG, biri JPG) | Model sınıfı değil biçimi öğrenebilir. Aynı biçimdekilerle başlamayı düşünün (`--extensions`, `--exact-size`) |

## Adım 2: Kısayol testi (modeli yanıltabilecek şeyler)
```
A --step shortcut-check
```
Yaprağa değil **arka plana** (köşelere) bakan basit bir program sınıfları ayırabiliyor mu ölçer, çekim aylarına ve metadata
eksikliğine bakar. Sonuç bir **risk göstergesidir**, kanıt değildir.
- Risk yüksekse: sonuçlara temkinli bakın, mutlaka başka kaynaktan dış doğrulama düşünün.
- "Çekim dönemi birbirinden ayrı sınıflar" varsa (örn. biri Mart'ta, diğeri Ağustos'ta çekilmiş), model mevsimi öğrenmiş olabilir.

## Adım 3: Sınıf isim dosyası (elle yazılır)
`configs/sablon/sinif_bilgileri_sablon.json` dosyasını kopyalayıp `veri/islenmis/<bitki>/<bitki>_sinif_bilgileri.json`
olarak kaydedin. Sınıf kimlikleri, ham klasör adından **öneki atıp küçük harfe çevirerek** elde edilir
(`tomato__N_K` → `n_k`). Türkçe adları siz yazarsınız; kullanıcıya bunlar gösterilir.

**Kategori (isteğe bağlı ama önerilir):** Her sınıfı bir sorun türü başlığına bağlayın: `saglikli`, `zararli`
(böcek/akar), `besin_eksikligi`, `hastalik`. Yazarsanız **her** sınıf için yazın. Tahmin çıktısında "Kategori" satırı
görünür, test raporuna **tür bazlı özet** eklenir (model tam sınıfı bilemese de sorunun türünü bulabildi mi?).

## Adım 4: Benzerlik ayarı (kalibrasyon) — en önemli adım
Amaç: aynı yaprağın tekrar çekimlerini bulup aynı gruba koymak, böylece test kümesine "ikiz" sızmasın.
```
A --step embedding-calibration
```
`raporlar/<bitki>/veri_hazirlama/12_gomme_kalibrasyonu_onizleme.jpg` resmine **gözle bakın**: yüksek benzerlikli çiftler
gerçekten aynı yaprak mı? Hangi puandan sonra farklı yapraklar başlıyor?

İki ayar vardır ve **veri setine bağlıdır** (hiçbir değeri doğrudan kopyalamayın):
| Ayar | Ne | Örnekler |
|---|---|---|
| `--embedding-threshold` | Gömme (parmak izi) benzerliği, 0–1 | narenciye 0,93; domates 0,96; asma/kahvede 0,92 neredeyse her çifti birleştirdi |
| `--dhash-threshold`, `--phash-threshold` | Küçültülmüş desen benzerliği | Normal arka plan: 8 ve 12. **Siyah/düz arka planda katı: 4 ve 8** |

**OLID I'de seçilen gömme eşikleri** (aynı veri kaynağı bile bitkiden bitkiye değişti): kış kabağı, kudret narı, lif kabağı
0,98; patlıcan, yılan kabağı 0,97; salatalık 0,965; su kabağı 0,96. Bant resimlerinde aynı yaprağın dönmüş/yan çekilmiş
kopyaları sık sık 0,95–0,98 aralığında görüldü; 0,97 hepsinde yetmedi.

**Etiket çelişkisi için ayrı eşik** (`CELISME_GOMME_ESIGI`, defter karar hücresi, varsayılan 0,98): iki farklı sınıfta görünen
aynı yaprağı bulmak içindir ve gruplama eşiğinden daha katıdır; yoksa benzer ama farklı yapraklar "çelişki" sayılır.

**Dev grup koruması:** Eşik fazla gevşekse bir sınıfın %10'undan büyük tek bir grup oluşur ve dışa aktarma durur
(örn. salatalıkta 0,96 ile 11/89). Bu bir hata değil, eşiği biraz sıkılaştırın uyarısıdır (0,965 çalıştı).

Seçim ölçütü: grup tablosunda **en büyük grup küçük kalsın** (zincirleme birleşme olmasın) ve resimde gerçek tekrarlar
yakalansın. Emin değilseniz gömmeyi kapatın (`--embedding-threshold 0`, varsayılan) ve yalnızca hash kullanın.

**Bilmeniz gereken sınır:** Aynı yaprağın **üst ve alt yüzü** gibi birbirine hiç benzemeyen çekimler yakalanamaz.

## Adım 5: Bölme provası (hiçbir şey yazmaz)
```
A --step export-split --suffix _v1 --dhash-threshold 4 --phash-threshold 8 --embedding-threshold 0.96 --dry-run
```
Ekranda şunlara bakın: grup sayısı, eğitim/doğrulama/test adetleri, **bağımsız sızıntı kontrolü (aynı sınıflı yakın çift = 0
olmalı)**, farklı sınıflı yakın çift sayısı.

| Hata/uyarı | Anlamı | Çözüm |
|---|---|---|
| "dev bir benzerlik grubu oluştu" | Eşikler gevşek, farklı nesneler birleşiyor | Eşikleri sıkılaştırın (hash 4/8, gömme yükseltin/kapatın); bölme **yazılmaz** |
| "Bağımsız kontrol: ... yakın çift kaldı" | Gruplama ile kontrol çelişiyor | Eşikleri gözden geçirin |

## Adım 6: Etiket çelişkisi kararı
Aynı fotoğraf iki sınıfta görünüyorsa:
- **Tek etiketli model:** `--exclude-label-conflicts` ile çıkarın (modeli şaşırtır). Provada kaç fotoğraf ve hangi sınıftan çıkacağına bakın;
  küçük sınıflar çok eriyorsa dikkat.
- **Çoklu etiket planı varsa:** bunlar aslında "iki sorun birlikte" olabilir; yeni bir bölme sürümüyle (`_v2`) geri alınabilir.
Ham dosyalar silinmez; yalnızca bölmeden çıkarılır.

## Adım 7: Bölmeyi yazın
Aynı komutu `--dry-run` **olmadan** çalıştırın. Yeni dosya yazılır:
`veri/islenmis/<bitki>/<bitki>_grup_tabanli_bolumler_v1.csv` ve `raporlar/<bitki>/veri_hazirlama/10_bolunme_disa_aktarma_v1.json`.
Mevcut bir dosyanın üzerine **yazılmaz**; yeni bir bölme için `--suffix _v2`.

Küçük sınıfları kontrol edin: **test kümesinde 20'den az fotoğraf olan sınıfın sonucu istatistiksel olarak zayıftır.**

## Adım 7b: Kararları YAML'a kaydedin
Bölmede kullandığınız kararları (kaynak, önek, eşikler, çelişki kararı, ek) bitkinin YAML'ına `hazirlik:` bölümü olarak
yazın. Elle yazabilirsiniz ya da güvenli yazıcıyı kullanın (yalnızca işaretli bloğu değiştirir, yorumlara dokunmaz,
önce farkı gösterir, hatalı ayarda hiçbir şey yazmaz): `src/hazirlik_yaz.py` içindeki `hazirlik_yaz(yaml_yolu, ayarlar)`
(varsayılan `uygula=False` yalnızca farkı gösterir; `uygula=True` yazar). Böylece bir yıl sonra "bu veriyi neden böyle
böldük" sorusunun cevabı bitkinin kendi dosyasındadır.

## Adım 8: Ayar dosyası (YAML)
`configs/sablon/sablon_bitki.yaml` dosyasını `configs/<bitki>.yaml` olarak kopyalayın, `<...>` işaretli yerleri doldurun.
Dikkat edilecekler:
- **Ön işleme:** Yaprak zaten ortadaysa/kırpılmışsa `crop_leaf: false`. Arka plan siyahsa `pad_color: [0, 0, 0]`.
- **Renk artırma kapalı kalır** (renk teşhiste önemli); açmak istiyorsanız bilinçli ve yorumla yazın.
- `near_duplicate_*` ayarları **Adım 4'te bölmede kullandığınız eşiklerle aynı** olmalı; `near_duplicate_policy: error` önerilir.
- Az örnekli sınıfları `low_reliability_classes` listesine yazın (bu sınıflar hep "incelemeye yönlendirildi" olur).
  **Kural:** bölmeden sonra testte yaklaşık 10'dan az fotoğrafı olan sınıfı "deneysel" işaretleyin. Defterde bu liste
  karar hücresindeki `DENEYSEL_SINIFLAR`'dır; defter onu YAML'daki `low_reliability_classes` alanına yazar.

## Adım 9: Eğitimden önceki kontroller (eğitmez)
```
python src/train.py --config configs/<bitki>.yaml --veri-kontrol
python src/train.py --config configs/<bitki>.yaml --shortcut-check
```
`--veri-kontrol` temiz geçmeli (uyarı yok, yakın çift 0). Raporlar `raporlar/<bitki>/veri_kontrol/` altında.

## Adım 10: Eğitim
```
python src/train.py --config configs/<bitki>.yaml --version-tag ilk-model
```
Model sürümlü yeni dosyaya yazılır, registry'ye **"aday"** olarak girer. Çıktıda şunlara bakın: eğitim ve doğrulama
doğruluğu arasındaki fark (büyükse ezber), güven eşiği seçilebildi mi.

## Adım 11: Test (tek seferlik)
```
python src/evaluate.py --plant <bitki> --version <sürüm>
```
Güven aralığına, **sınıf bazlı** ve (kategori yazıldıysa) **kategori bazlı** sonuçlara bakın; genel doğruluğa tek başına
güvenmeyin. Kategori özetini sonradan, daha önce ölçülmüş bir sürüm için de (modeli ve testi yeniden çalıştırmadan) üretebilirsiniz:
`python src/evaluate.py --plant <bitki> --version <sürüm> --kategori-ozeti` Aynı sürüm için tekrar
çalıştırmak `--yeniden-degerlendir` ister (test tekrar tekrar kullanılmasın diye).

## Adım 12: Dış doğrulama (mümkünse)
Başka kaynaktan/başka koşulda çekilmiş fotoğraflar `A --step export-external` ile CSV'ye dökülür, YAML'a
`external_validation_csv` olarak eklenir:
```
python src/evaluate.py --plant <bitki> --version <sürüm> --dis-dogrulama
```
Bu küme **model ya da eşik seçiminde kullanılmaz**, yalnızca raporlanır. Test sonucu iyi ama dış doğrulama kötüyse model
çekim koşuluna bağımlıdır; gerçek kullanıma hazır sayılmaz.

## Adım 13: Karar
- Sonuçlar (test, güven aralığı, sınıf bazlı, dış doğrulama) yeterliyse: `python src/registry.py aktif-yap --plant <bitki> --surum <sürüm>`
- Değilse model "aday" kalır, nedenini `python src/registry.py durum --plant <bitki> --surum <sürüm> --durum aday --not "..."` ile yazın.
- Daha iyi sonuç için en kalıcı çözüm genellikle **daha fazla ve daha çeşitli veridir**.

---

## Özet kontrol listesi
- [ ] Kaynak, lisans, tarih not edildi
- [ ] Sayılar belgeyle uyuşuyor, bozuk dosya yok
- [ ] Sınıflar aynı biçim/boyutta mı karar verildi
- [ ] Kısayol testi çalıştırıldı ve yorumlandı
- [ ] Sınıf isim dosyası yazıldı (Türkçe adlar)
- [ ] Benzerlik ayarı kalibre edildi, önizleme **gözle** denetlendi
- [ ] Bölme provası temiz (aynı sınıflı yakın çift = 0)
- [ ] Etiket çelişkisi kararı verildi
- [ ] Bölme yazıldı, küçük sınıflar işaretlendi
- [ ] YAML hazır, `--veri-kontrol` temiz
- [ ] Eğitim, test, (varsa) dış doğrulama
- [ ] Aktif/aday kararı ve gerekçesi kaydedildi
- [ ] Test kümesinde az fotoğraflı sınıflar "deneysel" işaretlendi, sonuçlar güven aralığıyla okundu
- [ ] Kısayol riski yüksekse bu `registry` notuna (`notes`) yazıldı
- [ ] Kayıt notu yazıldı: test doğruluğu, en zayıf sınıflar, karışan sınıflar, kısayol riski, "aday kalmalı" kararı

## Eski bir modelde sızıntı şüphesi varsa
Yeniden eğitmeden önce ölçün: modelin test tahminlerini (`04_model_test_sonuclari.csv`), veri kontrolünün eğitim–test benzer
çiftleriyle (`02_yakin_komsu_kontrolu.csv`) eşleyip test fotoğraflarını "eğitimde yakın kopyası var / yok" diye ikiye bölün ve
doğruluğu karşılaştırın. İki grup benzerse sızıntı sonucu şişirmiyordur (asma ve kahvede böyle çıktı); "yok" grubunda düşüş
varsa temiz bölmeyle yeniden eğitin. Sınır: hash'e dayanır, dönmüş/çevrilmiş kopyaları yakalamaz.

## Sık karşılaşılan durumlar
| Durum | Anlamı |
|---|---|
| "Hazır görüntü ham görüntüyle uyuşmuyor" | Hazır klasörde yanlış/eski dosya var; `prepared_image_directory` için yeni klasör verin |
| "'<sınıf>' sınıfında N/M görüntülük dev bir grup oluştu" (defter hücre 30) | Gömme eşiği çok gevşek; karar hücresinde `GOMME_ESIGI`'ni biraz yükseltin (örn. 0,96 → 0,965) |
| `--veri-kontrol` "N yakın görüntü çiftinin etiketleri farklı" | Gevşek ölçütle sayılır; kalibre eşikle bölünen verilerde genellikle zararsızdır (yalnızca benzer görünen farklı yapraklar). Aynı sınıflı bölümler arası yakın çift 0 olmalı |
| "Ön işleme ayarları farklı" | Ön işleme veya `image_size` değişti; yeni hazır klasör gerekir |
| "bölme dosyası modelin eğitiminden sonra değişmiş" | Test bölmesi değişmiş olabilir; değerlendirme bilerek durdu |
| `predict` "aktif model yok" der | Hiçbir model kendiliğinden aktif olmaz; `aktif-yap` veya `--version` kullanın |
