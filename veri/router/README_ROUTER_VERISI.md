# Bitki türü yönlendirici (router) verisi

Router, fotoğraftan bitki türünü belirler: `asma`, `kahve`, `diger_bilinmiyor`.
Bu klasör **şablon** içindir; içinde henüz gerçek `diger_bilinmiyor` verisi yoktur ve router eğitilemez.

## Kurallar

- Sahte veya sentetik "bilinmiyor" görüntüsü üretmeyin.
- İnternetten otomatik toplu veri indirmeyin; her görüntünün kaynağı ve kullanım izni belgelenmeli.
- Mevcut hastalık sınıflarını (örn. "Azot eksikliği") `diger_bilinmiyor` yapmayın. Bu sınıf,
  **desteklenmeyen bitkilerin ve yaprak olmayan görüntülerin** fotoğraflarıdır.
- `asma` ve `kahve` sınıfları için mevcut ham veri kullanılabilir (bitki türü etiketi olarak).
- Aynı/benzer görüntüler (`benzerlik_grubu`) tek bir bölüme (egitim/dogrulama/test) girmelidir.

## Hazırlık

1. Görüntüleri `veri/router/asma/`, `veri/router/kahve/`, `veri/router/diger_bilinmiyor/` altına koyun
   (klasörler yalnızca düzen içindir; asıl kayıt manifesttir).
2. `router_manifest_sablonu.csv` dosyasını `router_manifest.csv` olarak kopyalayıp doldurun.
   Sütunlar: `dosya_yolu, bitki_sinifi, benzerlik_grubu, kaynak, lisans_veya_izin_notu, bolum`
   (`bolum`: egitim / dogrulama / test).
3. `diger_bilinmiyor` satırlarında `kaynak` ve `lisans_veya_izin_notu` boş olamaz.
4. Her sınıf için en az `min_images_per_class` (configs/bitki_turu.yaml) görüntü gerekir.
5. Kontrol: `python src/train.py --config configs/bitki_turu.yaml --veri-kontrol`
   Veri hazır değilse hangi eksiklerin olduğunu açıkça yazar.

Router hazır olana kadar `python src/predict.py --plant <asma|kahve> --image <dosya>` kullanılır.
