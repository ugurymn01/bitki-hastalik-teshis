# Sonuçları okuma rehberi: doğruluk neden yüksek, neden düşük?

Bu belge, projeyi ilk kez gören biri (proje arkadaşları, jüri) için yazıldı. Cevapladığı sorular:

1. Sistem sorunu nasıl "buluyor"? Etiketi kim koydu, biz neden ayrıca etiketleme yapmadık?
2. Doğruluk yüzdesi neye bağlı? Yüksek çıkınca neden şüphelenmeliyiz?
3. Her veri setinde sonuç **neden** öyle çıktı?
4. Bir sonuca bakarken hangi sorular sorulmalı?

Sayıların kendisi [README.md](README.md) tablosunda, ayrıntıları `raporlar/<bitki>/<sürüm>/` altında, her modelin notu
`model_registry.json` içindedir. Burada **yorumu** anlatıyoruz.

---

## 1. Sistem sorunu nasıl buluyor?

Bir öğrenciye benzetin. Öğrenciye (modele) yüzlerce yaprak fotoğrafı gösteriyoruz ve her birinin altında cevabı yazıyor:
"sağlıklı", "azot eksikliği", "külleme". Öğrenci bir süre sonra desenleri kendi buluyor: yaprağın rengi, lekenin şekli, damarların
durumu. Sonra hiç görmediği fotoğraflarla sınıyoruz; doğru bildiği oran **test doğruluğu**.

Teknik olarak: her bitki için ImageNet'te önceden eğitilmiş bir **ResNet18** alınır, o bitkinin fotoğraflarıyla ikinci kez eğitilir
(önce yalnızca son katman, sonra son bloklar). Modelin çıktısı: **tahmin edilen sınıf, güven yüzdesi, ikinci tahmin** ve bir karar:
güven %70'in (bazı modellerde doğrulamadan seçilen değerin) üstündeyse "otomatik sonuç", altındaysa "incelemeye yönlendirildi".

**Önemli sınırlar**
- Model **yalnızca eğitildiği sınıfları** tanır. Kahve modeli sadece besin eksikliklerini bilir; kahve pası fotoğrafı gösterirseniz
  "potasyum eksikliği" der (güveni düşükse "incelemeye yönlendirir"). "Bilmiyorum" diyemez.
- Bitkinin hangisi olduğunu **biz söylüyoruz** (`--plant`). Otomatik bitki tanıyan yönlendirici, "bilinmeyen/yaprak olmayan" fotoğraf
  verisi toplanana kadar kapalı.
- Fotoğrafın **tamamına** bakar. Lekenin nerede olduğunu göstermez, tek karede birden çok yaprağı ayrı ayrı değerlendirmez.

## 2. Neden ayrıca etiketleme yapmadık?

**Etiketler zaten var.** Kullandığımız veri setlerinde fotoğraflar sınıf klasörlerine ayrılmış (`Powdery Mildew/`, `healthy/` ...).
Klasör adı = etiket. Bu etiketleri veri setini yayınlayanlar koymuştur. Biz onlara güveniyoruz ve **kendimiz doğrulamadık**; bu bir
varsayımdır. Etiket hatası olabileceğine dair izler gördük: kahvede farklı sınıflarda çok benzer fotoğraflar, zeytinde farklı
etiketli ama neredeyse aynı görünen 70 çift. Bu tür çiftleri veri hazırlama adımında işaretliyoruz, ama hangisinin doğru olduğuna
uzman olmadan karar veremeyiz.

**Görevimiz "tüm fotoğrafa tek etiket".** Bu görev için fotoğraf başına bir sınıf adı yeterli. Ek etiket (çerçeve, maske) şu işler
için gerekir:
- lekenin **yerini** göstermek (nesne tespiti, segmentasyon),
- tek karede birden çok yaprağı/leke türünü ayırmak,
- aynı yaprakta iki sorunu birlikte işaretlemek (çoklu etiket).

Bunlar bu projenin kapsamı dışında kaldı: çok zaman ve **bitki patolojisi uzmanı** ister (yanlış çizilmiş bir çerçeve modele yanlış
şey öğretir). Roboflow'daki marul verisi çerçeve etiketlidir; kullanılacaksa çerçeveleri kırpıp sınıflandırma verisine çevirmek
bir seçenektir (henüz yapılmadı).

## 3. Doğruluk neye bağlı? Genel ilkeler

Bir test sonucunu yorumlarken beş şeye bakın:

| Neden | Ne yapar | Biz ne yapıyoruz |
|---|---|---|
| **Veri miktarı** | Az fotoğrafla model desenleri tam öğrenemez, düşük çıkar. | Sınıf başına örnek sayısını raporlarız. |
| **Sınıfların birbirine benzemesi** | Gözle bile karışan sınıflarda (azot ve azot+potasyum, gri leke ve geç yanıklık) hata artar. | Karışıklık matrisine ve "tür doğruluğu"na bakarız. |
| **Küçük test seti** | 10 fotoluk sınıfta bir fotoğraf %10 eder; "%100" ya da "%50" tesadüf olabilir. | %95 güven aralığı ve sınıf başına destek sayısını yazarız. |
| **Sızıntı** | Aynı yaprağın iki fotoğrafı hem eğitimde hem testte olursa model ezberden bilir; doğruluk **şişer**. | Benzer fotoğrafları grupla aynı tarafa koyarız. Bu yüzden sonuçlarımız eski çalışmalardan **düşük ama dürüst**. |
| **Kısayol** | Model yaprak yerine arka plana, ışığa, güne bakabilir; veri setinde mükemmel, gerçek hayatta çöker. | Köşelere bakan basit bir programla "kısayol testi" yapar, riski raporlarız. |

**Pratik kural:** Doğruluk yüksekse önce "neden bu kadar kolay?" diye sorun. Düşükse "veri mi az, sınıflar mı benziyor?" diye sorun.

## 4. Her veri setinde sonuç neden böyle?

> Sayılar test kümesindendir. "Aday" model ürün kararı için kullanılmaz.

### Asma (%97,8, aktif)
**Yüksek çünkü:** 4 sınıf var, 2.070 fotoğraf, sınıflar gözle ayırt edilebilir (küllemenin beyaz tozu, bakteriyel çürüklük gibi).
**Ama:** Arka plana bakan basit program tek başına %77 yapıyor (kısayol riski yüksek), yani sonucun bir kısmı çekim koşulundan olabilir.
Eğitim-test arası benzer çiftleri ölçtük: yakını olan ve olmayan test fotoğraflarında doğruluk aynı (%100 / %97,4), yani **sızıntı
doğruluğu şişirmiyor**. Bu test yalnızca hash benzerliğine bakar, döndürülmüş kopyaları yakalamaz.

### Kahve (%85,8, aktif)
**Orta-yüksek çünkü:** 9 sınıf, 1.785 fotoğraf, besin eksikliklerinin görünümü kısmen birbirine benziyor. Kısayol riski yüksek.
**Etiket gürültüsü** belirtisi var (farklı sınıflarda çok benzer fotoğraflar). Sızıntı testi temiz. Model **kahve hastalıklarını bilmez**.

### Narenciye (%90,6, aday, üretime alınmaz)
**Yüksek görünüyor ama güvenilmez:** Başka bir kaynaktan gelen sağlıklı yaprakların yaklaşık %43'ü hastalıklı sanıldı. Model hastalığı
değil fotoğraf stilini öğrenmiş. Bu, **dış doğrulamanın** (modeli hiç görmediği farklı bir kaynakla sınamanın) neden gerekli olduğunu
gösteren en net örnek.

### OLID I sebzeleri (domates besin eksikliği, patlıcan, kış/kudret narı/lif/yılan/su kabağı, salatalık): %53 ile %75 arası, toplam %64,0 (444/694)
**Düşük çünkü:**
1. **Besin eksikliği ayırt etmesi zor.** Azot, potasyum, azot+potasyum eksikliği yaprakta birbirine yakın görünür. Salatalıkta tam sınıf
   doğruluğu %68 iken **tür** doğruluğu (besin eksikliği mi değil mi) %97: model "bir sorun var" demeyi biliyor, "hangisi" demekte zorlanıyor.
2. **Veri az:** bitki başına 249 ile 997 fotoğraf; sınıf başına 3-15 test fotoğrafı. Sonuçlar kaba, bazı sınıflar "deneysel".
3. **Aynı yaprak tekrar tekrar çekilmiş.** Biz kopyaları aynı tarafa koyduk; bu yüzden eski, sızıntılı çalışmalara göre sayılar düşük ama gerçekçi.
4. **Kısayol riski yüksek** (patlıcan, yılan kabağı, salatalık): iyi görünen sonucun bir kısmı çekim koşulundan olabilir.
Örnek: yılan kabağında sağlıklı yaprak neredeyse hiç tanınmıyor (1/9), su kabağında 8 sınıf deneysel.

### Domates hastalık, Taiwan (%80,4, aday)
**Orta çünkü:** 622 orijinal fotoğraf (sınıf başına 67-157), birbirine benzeyen hastalıklar (gri leke, siyah küf, geç yanıklık).
Sağlıklı/hastalık ayrımı %100, hastalığın türü %76. Kısayol riski orta: bakteriyel leke kırmızı kumaşta, siyah küf siyah fonda çekilmiş.
**Veri setinin 5.616 augmentation kopyasını bilerek kullanmadık:** aynı yaprağın çevrilmiş halini hem eğitime hem teste koymak sonucu
şişirirdi. Eğitim sırasında dönme/parlaklık augmentation'ı denedik, test doğruluğu değişmedi (%80,4); bu yüzden kapalı.

### Mango (%99,3, ama yeni günlerde %42,8, aday, üretime alınmaz)
**Yüksek çünkü:** 4.000 fotoğraf, sınıflar belirgin, ve (asıl neden) **her sınıf başka günlerde çekilmiş**. Sağlıklı yaprakların hepsi
31 Aralık 2021'de çekilmiş. Test fotoğraflarının %94'ü eğitimdekilerle aynı saat içinde çekilmiş.
**Gün bazlı doğrulama** (bir günü eğitimden tamamen çıkarıp yalnızca teste koyduk) sonucu: antraknoz %100, die back %98, külleme %43,
is küfü %0,5. Toplam %42,8. Yani model yeni bir oturumda iki sınıfta çöküyor. Nedeni çekim koşulu ya da o günkü yaprakların farklı
görünmesi olabilir; ikisini ayıramadık. Ayrıntı: [README.md](README.md) "Mango" bölümü.
Not: Kaggle'daki %97-98 sonuçların sızıntıdan geldiğini düşünmüştük; kopyaları ayırınca da %99,3 çıktı, yani asıl risk sızıntı değil **çekim oturumu**.

### Zeytin (%90,6, aday, demo amaçlı)
**Yüksek çünkü:** 3.398 fotoğraf, 3 belirgin sınıf (sağlıklı, akar, halkalı leke), yapraklar düz arka planda tek tek çekilmiş.
**Dikkat:** (1) Kaggle'ın hazır train/test bölmesinde 24 birebir aynı dosya iki tarafta da vardı, o bölmeyi kullanmadık.
(2) Eğitimde çok yakın benzeri olan test fotoğraflarında doğruluk %98,8, diğerlerinde %89,0: sızıntı yaklaşık 1,5 puan şişiriyor.
(3) **Kaynak etkisi:** dosya adı kalıbı sınıfa göre çok farklı (farklı kişi/kamera). Model sınıfın en çok görülen kaynağında çok iyi
(sağlıklı harf+sayı adlılarda %97) ama aynı sınıfın az görülen kaynağında düşük (sağlıklı IMG_ adlılarda %81, peacock spot harf+sayı adlılarda %70).
Yani yaprağın yanında fotoğrafın kaynağına da bakıyor olabilir; gerçek hayat doğruluğu muhtemelen daha düşük (küçük örneklerden kaba çıkarım).
(4) Peacock spot en çok sağlıklıyla (15) ve akarla (12) karışıyor; farklı etiketli 70 yakın çift etiket gürültüsüne işaret edebilir.

### Çilek (%96,0, aday, demo amaçlı)
**Yüksek çünkü:** 2.489 fotoğraf, 7 sınıf ve sınıfların çoğu birbirinden **farklı organ/sahne** gösteriyor (çiçek, yaprak, meyve); çiçek yanıklığı gibi sınıflar
yapraktan çok farklı göründüğü için kolay ayrılıyor. Bu yüzden yüksek doğruluğun bir kısmı meşru.
**Dikkat:** (1) **Sağlıklı sınıf yok:** model hiç "sağlıklı" diyemez, sağlıklı yaprak gösterilirse yine bir hastalık seçer. Sınıfların bir kısmı yaprak değil meyve/çiçek.
(2) Veri aslında **segmentasyon** verisi (çokgenli etiket); biz fotoğraf başına tek etiket kullandık, iki hastalık içeren 9 fotoğrafı çıkardık.
(3) Yazarların hazır bölmesinde test fotoğraflarının %6'sının train'de çok yakın benzeri vardı; kendi gruplu bölmemizi yaptık. Kalan sızıntı yaklaşık 2 puan.
(4) **EXIF'siz fotoğraflarda doğruluk %83, EXIF'lilerde %98:** fotoğraflar internetteki farklı kaynaklardan toplanmış; EXIF'i olmayanlar daha zor ya da farklı kaynaktan.
Antraknoz meyve çürüklüğünün %97'sinde EXIF yok ve testte yalnızca 14 fotoğrafı var (%79), yani sonucu kaba.
(5) Aynı çiçeğin art arda 25 karesi gibi video-kare benzeri fotoğraflar var; bu yüzden gruplamayı dikkatle yapmak gerekti.

### Çay (%78,8, CLIP ile %82,7, aday)
**Orta çünkü:** 7 sınıf (6 hastalık/zararlı, 1 sağlıklı), beyaz arka planlı telefon fotoğrafları; sınıflar birbirine benzeyen leke türleri.
**Dikkat:** (1) **Rastgele bölme %86,0 verdi, gruplu bölme %78,8:** aynı yaprağın kopyaları testte olunca sonuç yaklaşık 7 puan şişiyor. Bu yüzden rastgele bölmeyi (`cay_rastgele`) kullanmıyoruz, yalnızca ders olarak tutuyoruz.
(2) CLIP + lojistik regresyon ResNet18'den yaklaşık 4 puan iyi çıktı (test 791 fotoğraf); fark güven aralıklarında bir miktar örtüşüyor.
(3) Beyaz arka plan: gerçek tarla görüntüsünde doğruluk bilinmiyor. Kısayol riski düşük.

### Patates (%69,4, aday, ön eleme için)
**Düşük çünkü:** tarla koşulları, çok telefon, ve sınıflar **neden kategorisine** göre (mantar, bakteri, virüs, zararlı...) kurulmuş; görsel olarak ayrışmayan sınıflar var.
**Dikkat:** (1) CLIP de aynı bölmede %69,4 verdi: model değiştirmek sonucu oynatmıyor, sınır büyük ihtimalle verinin belirsizliğinde.
(2) Zayıf sınıflar: Phytophthora %38, zararlı %60, virüs %61; bakteri %92.
(3) 428 sorunlu yapraktan 17'si sağlıklı sanıldı (ön eleme için yararlı) ama virüslü yaprakların %14'ü kaçıyor.
(4) %70 güven eşiğinde otomatik karar %77,9 doğru: eşik güvenilir değil. Nematod yalnızca 10 test fotoğrafı: deneysel.

### Elma (%92,5, CLIP ile %93,7, aday)
**Yüksek görünür ama dayanağı dar:** 6.100 fotoğrafın çoğu aynı yaprağın türevi (çevirme, kaydırma, parlaklık). Anahtar nokta eşleştirmesiyle (SIFT + RANSAC) gruplayınca yaklaşık 320 bağımsız sahne kaldı; testte 59 sahne var.
**Dikkat:** (1) **Yazarların hazır Train/Test bölmesi %98,4 sızdırıyor**, o yüzden kullanmadık, sahne bazlı yeniden böldük.
(2) Sahne bazlı doğruluk %96,6 (57/59), ama sahne sayısı az olduğu için gerçekçi aralık geniş (yaklaşık %88,5-99,1).
(3) Mozaik %100, sağlıklı %99, **alternarya %82:** küçük ya da siyah lekeli yaprağı sağlıklı sanıyor; 69 yanlışın hepsi yalnızca 7 sahnede toplanıyor.
(4) **Güven eşiği hata yakalamıyor:** yanlış tahminlerin ortanca güveni %96,6.
(5) Mozaik ile sağlıklı arka planla %87 ayrışıyor: başarının bir kısmı çekim koşulundan gelebilir. Başka elma hastalıkları verilmedi, model onları bu 3 sınıftan birine atar.

### Papaya (%76,0, CLIP ile %74,9, aday, üretime alınmaz)
**Düşük çünkü:** 8 sınıf (şans %12,5), az bağımsız sahne ve beyaz arka planlı izole yapraklar. Eğitim doğruluğu %99,9, doğrulama %75,4: model ezberliyor.
**Dikkat:** (1) İndirilen "ham" paketin %56'sı artırma ürünüydü ve **farklı sınıf klasörlerinde birebir aynı dosyalar** vardı (121 görüntü çıkarıldı). Etiketi güvenilmeyen veriyle eğitmek yerine bunları böldük.
(2) **Sağlıklı yaprakların yarısı hasta sanılıyor** (yanlış alarm); tersi, hasta yaprağın sağlıklı sanılması %3,9. Yani "hasta olabilir" yönünde temkinli, ama "sağlıklı" cevabına güvenilmez.
(3) Hastalık türü sık karışıyor: tür düzeyinde %95, tam sınıfta %84.
(4) Antraknoz (7 sahne) ve mealybug (11 sahne) deneysel: sonuçları kaba. Antraknoz klasörünün tamamı png, dosya biçimi sınıfa bağlı.
(5) Güven değeri bilgi taşıyor (%70 eşikte %86,5 doğru), elmanın tersine.

## 5. Bir sonuca bakarken sormanız gereken sorular

1. Test kaç fotoğraf? Sınıf başına kaç? (Güven aralığı geniş mi?)
2. Aynı yaprağın kopyaları eğitim ve testte ayrıldı mı? (Grup tabanlı bölme, sızıntı kontrolü 0 mu?)
3. Kısayol riski ne? (Sınıflar farklı gün/kaynak/arka planda mı çekilmiş?)
4. Sınıflar birbirine benziyor mu? (Tür doğruluğu, tam sınıf doğruluğundan ne kadar yüksek?)
5. Model hiç görmediği farklı bir kaynakta çalışıyor mu? (Dış doğrulama / gün bazlı doğrulama var mı?)
6. Hangi sınıflar "deneysel"?

## 6. Sık sorulanlar

| Soru | Kısa cevap |
|---|---|
| Etiketi kim koydu? | Veri setini yayınlayanlar. Klasör adı etikettir. Biz doğrulamadık. |
| Biz neden etiketleme yapmadık? | Görev "tüm fotoğrafa tek etiket"; etiketler hazır. Yer gösteren etiket (çerçeve/maske) için uzman ve çok zaman gerekir. |
| Sistem lekenin yerini gösterebilir mi? | Hayır. Tüm fotoğrafı sınıflandırır. |
| Bilmediği bir hastalığı tanır mı? | Hayır. Sadece eğitildiği sınıflar arasından seçer; emin değilse "incelemeye yönlendirir". |
| Neden bitki adını biz söylüyoruz? | Bitki tanıyan yönlendirici henüz yok (bilinmeyen/yaprak olmayan fotoğraf verisi gerekiyor). |
| Neden bizim sonuçlar makalelerdekinden düşük? | Makaleler çoğu zaman aynı yaprağın kopyalarını eğitim ve teste dağıtır; biz ayırıyoruz. Bunu her veri için kanıtlayamayız (mango'da kanıtlamadık, tam tersi çıktı), ama sızıntıya karşı önlemimiz bilinçli. |
| Yüksek doğruluk iyi değil mi? | Önce "neden bu kadar kolay?" diye sorun: sızıntı, kısayol, tek günde çekilmiş sınıf. |
| Neden test kümeleri küçük? | Veri setleri küçük, bir kısmı da kopya. Küçük testte yüzde sayıları gürültülüdür; güven aralığına bakın. |
| Neden güven eşiği %70 (bazen %50)? | Doğrulama kümesi büyükse oradan seçilir; küçükse yedek değer %70. Küçük doğrulama kümesinden seçilen eşik gürültülüdür. |
| Hangi model kullanılabilir? | Şu an "aktif" olanlar asma ve kahvedir, onlar da prototiptir. Hiçbir model tek başına karar için kullanılmamalı. |
| Bu sonuç jüriye nasıl anlatılır? | Doğruluğun yanında sızıntı kontrolünü, kısayol riskini ve (varsa) gün bazlı doğrulamayı birlikte verin. Yüksek ama kanıtsız sayı yerine düşük ama ölçülmüş sayı daha savunulabilir. |
