"""Aynı nesnenin tekrar çekimlerini (yakın görüntüleri) bulma: algısal hash + derin gömme (embedding).

Hem `prepare_dataset.py` (bölme öncesi gruplama) hem de bölme sonrası BAĞIMSIZ sızıntı kontrolü bu
modülü kullanır. Kontrol, CSV'deki `benzerlik_grubu` sütununa güvenmez: görüntüleri yeniden okur.

Neden iki yöntem?
- dHash/pHash küçük kaydırmalarda çalışır ama aynı yaprağın farklı pozda/döndürülmüş tekrar çekimlerini
  kaçırır; eşiği gevşetince de farklı yapraklar karışmaya başlar.
- ImageNet ön eğitimli ResNet18 gömmeleri (kosinüs benzerliği) aynı yaprağı poz değişse de yakalar
  (narenciye verisinde gözle doğrulandı: aynı yaprak ≥ 0,945; farklı yapraklar ≤ 0,90).
İki yöntemin birleşimi (OR) kullanılır; fazla birleştirmek yalnızca bölmeyi kısıtlar, sızıntıyı artırmaz.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Bölme öncesi gruplamada ve bölme sonrası denetimde kullanılan varsayılan eşikler.
SIKI_DHASH, SIKI_PHASH = 4, 8  # eski muhafazakâr eşikler (yetersiz bulundu; geriye dönük bilgi)
GEVSEK_DHASH, GEVSEK_PHASH = 8, 12
# Gömme eşiği VERİ SETİNE BAĞLIDIR: narenciyede 0.92 aynı yaprakları ayırıyor, ama asma/kahvede aynı eşik
# neredeyse her çifti 'benzer' sayar. Bu yüzden varsayılan KAPALI (0); her veri seti için
# `prepare_dataset --step embedding-calibration` ile kalibre edilip açıkça verilir.
VARSAYILAN_EMBEDDING_ESIGI = 0.0
NARENCIYE_ONERILEN_ESIK = 0.92


def gri_oku(yol: str | Path) -> np.ndarray:
    """Unicode yollarda da çalışır (cv2.imread Windows'ta ASCII olmayan yollarda başarısız olur)."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    gri = None
    if veri.size:
        # Hash 8x8/32x32'ye indirgenir; büyük JPEG'leri 1/4 ölçekte çözmek çok daha hızlıdır.
        gri = cv2.imdecode(veri, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if gri is None or min(gri.shape[:2]) < 64:
            gri = cv2.imdecode(veri, cv2.IMREAD_GRAYSCALE)
    if gri is None:  # OpenCV'nin desteklemediği biçimler için PIL yedeği
        with Image.open(yol) as goruntu:
            gri = np.asarray(goruntu.convert("L"))
    return gri


def dhash_ve_phash(yol: str | Path) -> tuple[int, int]:
    gri = gri_oku(yol)
    dh_resim = cv2.resize(gri, (9, 8), interpolation=cv2.INTER_AREA)
    dh_bitleri = (dh_resim[:, 1:] > dh_resim[:, :-1]).flatten()
    dhash = int("".join("1" if bit else "0" for bit in dh_bitleri), 2)

    ph_resim = cv2.resize(gri, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(ph_resim)[:8, :8]
    esik = float(np.median(dct.flatten()[1:]))  # DC bileşeni hariç standart pHash eşiği
    phash = int("".join("1" if bit else "0" for bit in (dct > esik).flatten()), 2)
    return dhash, phash


def hamming(ilk: int, ikinci: int) -> int:
    return (int(ilk) ^ int(ikinci)).bit_count()


def _bit_sayisi(dizi: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(dizi).astype(np.int32)
    return np.unpackbits(dizi.view(np.uint8).reshape(len(dizi), 8), axis=1).sum(axis=1).astype(np.int32)


_ONBELLEK: dict = {}  # (yol, değişim zamanı, boyut) -> (dhash, phash); aynı süreçte tekrar hesaplamayı önler
_GOMME_ONBELLEK: dict = {}


def _anahtar(yol) -> tuple:
    durum = Path(yol).stat()
    return (str(yol), durum.st_mtime_ns, durum.st_size)


def hashleri_hesapla(yollar: list) -> tuple[np.ndarray, np.ndarray]:
    dh, ph = [], []
    for yol in yollar:
        try:
            anahtar = _anahtar(yol)
            if anahtar not in _ONBELLEK:
                _ONBELLEK[anahtar] = dhash_ve_phash(yol)
            d, p = _ONBELLEK[anahtar]
        except (OSError, ValueError, cv2.error) as hata:
            raise ValueError(f"Görüntü hash'lenemedi: {yol} ({hata})") from hata
        dh.append(d)
        ph.append(p)
    return np.array(dh, dtype=np.uint64), np.array(ph, dtype=np.uint64)


class GommeKullanilamiyor(RuntimeError):
    """ImageNet ağırlıkları yüklenemedi (ör. internet/önbellek yok)."""


def gommeleri_hesapla(yollar: list, toplu: int = 64) -> np.ndarray:
    """ImageNet ön eğitimli ResNet18 ortalama-havuz çıktısı (512 boyut), L2-normalize."""
    import torch
    from torchvision import models, transforms

    yollar = [str(y) for y in yollar]
    anahtarlar = [_anahtar(y) for y in yollar]
    eksik = [i for i, a in enumerate(anahtarlar) if a not in _GOMME_ONBELLEK]
    if eksik:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception as hata:  # ağ/önbellek sorunları
            raise GommeKullanilamiyor(
                "ImageNet ağırlıkları yüklenemedi; gömme tabanlı benzerlik kontrolü atlandı "
                f"(yalnızca hash kullanılır). Ayrıntı: {hata}") from hata
        model.fc = torch.nn.Identity()
        cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(cihaz).eval()
        donusum = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        def yukle(yol):
            with Image.open(yol) as g:
                g.draft("RGB", (512, 512))  # büyük JPEG'leri hızlı çöz
                return donusum(g.convert("RGB"))

        with torch.inference_mode():
            for bas in range(0, len(eksik), toplu):
                dilim = eksik[bas:bas + toplu]
                x = torch.stack([yukle(yollar[i]) for i in dilim]).to(cihaz)
                v = torch.nn.functional.normalize(model(x), dim=1).cpu().numpy()
                for i, vektor in zip(dilim, v):
                    _GOMME_ONBELLEK[anahtarlar[i]] = vektor
    return np.stack([_GOMME_ONBELLEK[a] for a in anahtarlar]).astype(np.float32)


def bolumler_arasi_yakin_ciftler(tablo: pd.DataFrame, yol_sutunu: str, bolum_sutunu: str,
                                 grup_sutunu: str | None = None, sinif_sutunu: str | None = None,
                                 dhash_esigi: int = GEVSEK_DHASH, phash_esigi: int = GEVSEK_PHASH,
                                 embedding_esigi: float | None = None, uyari=print) -> pd.DataFrame:
    """FARKLI bölümlerdeki yakın görüntü çiftlerini döndürür.

    Bir çift, (dHash<=eşik VE pHash<=eşik) VEYA (gömme kosinüsü>=embedding_esigi) ise yakın sayılır.
    """
    tablo = tablo.reset_index(drop=True)
    dh, ph = hashleri_hesapla(tablo[yol_sutunu].astype(str).tolist())
    gomme = None
    if embedding_esigi:
        try:
            gomme = gommeleri_hesapla(tablo[yol_sutunu].astype(str).tolist())
        except GommeKullanilamiyor as hata:
            uyari(f"UYARI: {hata}")
    bolum = tablo[bolum_sutunu].astype(str).to_numpy()
    satirlar = []
    for i in range(len(tablo) - 1):
        d = _bit_sayisi(dh[i] ^ dh[i + 1:])
        p = _bit_sayisi(ph[i] ^ ph[i + 1:])
        hash_yakin = (d <= dhash_esigi) & (p <= phash_esigi)
        kos = gomme[i + 1:] @ gomme[i] if gomme is not None else None
        gomme_yakin = (kos >= embedding_esigi) if kos is not None else np.zeros(len(d), dtype=bool)
        secim = np.flatnonzero((hash_yakin | gomme_yakin) & (bolum[i + 1:] != bolum[i]))
        for k in secim:
            j = i + 1 + int(k)
            satir = {
                "bolum_a": bolum[i], "bolum_b": bolum[j],
                "dosya_a": tablo.loc[i, yol_sutunu], "dosya_b": tablo.loc[j, yol_sutunu],
                "dhash_uzakligi": int(d[k]), "phash_uzakligi": int(p[k]),
                "kosinus": float(kos[k]) if kos is not None else float("nan"),
                "yontem": "hash+gomme" if hash_yakin[k] and gomme_yakin[k] else ("hash" if hash_yakin[k] else "gomme"),
            }
            if sinif_sutunu:
                satir["sinif_a"], satir["sinif_b"] = tablo.loc[i, sinif_sutunu], tablo.loc[j, sinif_sutunu]
            if grup_sutunu:
                satir["ayni_grup"] = bool(tablo.loc[i, grup_sutunu] == tablo.loc[j, grup_sutunu])
            satirlar.append(satir)
    sonuc = pd.DataFrame(satirlar, columns=[
        "bolum_a", "bolum_b", "dosya_a", "dosya_b", "dhash_uzakligi", "phash_uzakligi", "kosinus", "yontem",
        *(["sinif_a", "sinif_b"] if sinif_sutunu else []), *(["ayni_grup"] if grup_sutunu else [])])
    # En kesin (en yüksek benzerlik) çiftler üstte
    return sonuc.sort_values(["kosinus", "dhash_uzakligi"], ascending=[False, True],
                             na_position="last").reset_index(drop=True)


def yakin_cift_ozeti(ciftler: pd.DataFrame, toplam_goruntu: int, test_bolumu: str | None = None) -> dict:
    """Çiftlerden kaç farklı görüntünün etkilendiğini ve bölüm çiftlerine dağılımı özetler."""
    if ciftler.empty:
        return {"yakin_cift_sayisi": 0, "etkilenen_goruntu_sayisi": 0, "bolum_ciftleri": {},
                "test_goruntusu_etkilenen": 0 if test_bolumu else None}
    etkilenen = set(ciftler["dosya_a"]) | set(ciftler["dosya_b"])
    dagilim = (ciftler.assign(c=ciftler["bolum_a"] + " - " + ciftler["bolum_b"])["c"].value_counts().to_dict())
    ozet = {
        "yakin_cift_sayisi": int(len(ciftler)),
        "etkilenen_goruntu_sayisi": len(etkilenen),
        "etkilenen_oran": len(etkilenen) / max(toplam_goruntu, 1),
        "bolum_ciftleri": {k: int(v) for k, v in dagilim.items()},
        "farkli_grupta_olan_cift": int((~ciftler["ayni_grup"]).sum()) if "ayni_grup" in ciftler else None,
    }
    if test_bolumu:
        test_dosyalari = set(ciftler.loc[ciftler["bolum_a"] == test_bolumu, "dosya_a"]) | \
            set(ciftler.loc[ciftler["bolum_b"] == test_bolumu, "dosya_b"])
        ozet["test_goruntusu_etkilenen"] = len(test_dosyalari)
    return ozet


def cift_onizlemesi(ciftler: pd.DataFrame, en_fazla: int = 12, kucuk: int = 160) -> Image.Image | None:
    """En yakın çiftleri yan yana gösteren kontakt sayfası (insan incelemesi için)."""
    from PIL import ImageDraw
    secili = ciftler.head(en_fazla)
    if secili.empty:
        return None
    sayfa = Image.new("RGB", (kucuk * 2 + 30, (kucuk + 24) * len(secili)), "white")
    cizim = ImageDraw.Draw(sayfa)
    for sira, satir in enumerate(secili.itertuples()):
        y = sira * (kucuk + 24)
        for kol, yol in enumerate((satir.dosya_a, satir.dosya_b)):
            with Image.open(yol) as g:
                g.draft("RGB", (kucuk * 2, kucuk * 2))
                g = g.convert("RGB")
                g.thumbnail((kucuk, kucuk))
                sayfa.paste(g, (kol * (kucuk + 10) + 5, y + 20))
        kos = "" if np.isnan(satir.kosinus) else f" cos {satir.kosinus:.3f}"
        cizim.text((5, y + 4), f"{satir.bolum_a} <> {satir.bolum_b} | dHash {satir.dhash_uzakligi} "
                               f"pHash {satir.phash_uzakligi}{kos}", fill="black")
    return sayfa
