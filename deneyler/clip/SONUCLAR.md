# CLIP ve ResNet18 karşılaştırması

Yöntem: dondurulmuş CLIP ViT-B/32'nin 512 boyutlu görüntü vektörü üzerine lojistik regresyon (TÜBİTAK teklifindeki yöntem). ResNet18 ise iki aşamalı ince ayarlı ana modelimiz. İkisi de aynı grup tabanlı bölmeyle, aynı test setinde ölçüldü. Kod: `deneyler/clip/clip_karsilastirma.py`, ham sonuç: `sonuclar.csv`.

| Bitki | Test foto | ResNet18 | CLIP | Fark (puan) | CLIP %95 GA |
|---|---|---|---|---|---|
| zeytin | 509 | %90,6 | %95,9 | +5,3 | %93,8–%97,3 |
| cay | 791 | %78,8 | %82,7 | +3,9 | %79,9–%85,2 |
| cilek | 372 | %96,0 | %98,7 | +2,7 | %96,9–%99,4 |
| elma | 920 | %92,5 | %93,7 | +1,2 | %91,9–%95,1 |
| narenciye | 85 | %90,6 | %91,8 | +1,2 | %84,0–%96,0 |
| asma | 312 | %97,8 | %98,4 | +0,6 | %96,3–%99,3 |
| mango | 599 | %99,3 | %99,3 | +0,0 | %98,3–%99,7 |
| patates | 458 | %69,4 | %69,4 | +0,0 | %65,1–%73,5 |
| papaya | 525 | %76,0 | %74,9 | -1,1 | %71,0–%78,4 |
| kahve | 268 | %85,8 | %81,0 | -4,8 | %75,8–%85,2 |
| domates_hastalik | 92 | %80,4 | %72,8 | -7,6 | %63,0–%80,9 |

Ortalama fark: +0,12 puan (yuvarlanmamış değerlerle)
CLIP daha iyi 6, eşit 2, daha kötü 3 bitki.

Uyarılar:
- Küçük test setlerinde (narenciye 85, domates_hastalik 92) sonuç oynaktır. Farkların anlamlı olup olmadığını (eşleştirilmiş test) ayrıca hesaplamadık; yalnızca zeytinde fark güven aralığının dışında görünüyor.
- CLIP'in düzenlileştirme parametresi C, her bitkide arama aralığının üst sınırına (100) denk geldi; daha büyük C biraz daha iyi sonuç verebilir.
- Kararı bitki bitki test sonucuna bakarak vermiyoruz (test setiyle seçim yapmak sonucu şişirir). Ana model ResNet18 kalır, CLIP karşılaştırma olarak raporlanır.
- Bu tablo yalnızca sızıntı kontrollü bölmesi olan 11 bitkiyi kapsar.
