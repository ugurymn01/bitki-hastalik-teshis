"""CLIP ile EĞİTİMSİZ (zero-shot) bitki türü tanıma testi.

Soru: Sisteme bir yaprak fotoğrafı yüklenince CLIP, hangi bitkiye ait olduğunu "hazır" bilgisiyle ne kadar doğru bulur?
Bu, bitki türü yönlendiricisi (router) için bir fizibilite testidir; hiçbir model eğitilmez, hiçbir proje dosyası değişmez.

- Görüntüler: her bitkinin TEST bölümünden rastgele en fazla N tanesi (varsayılan 120). Eğitimsiz olduğu için sızıntı sorunu yok.
- domates ve domates_hastalik aynı tür sayılır ("domates").
- Çıktılar bu betiğin bulunduğu klasöre yazılır: bitki_turu_sonuc.csv, bitki_turu_karisiklik.csv

Kullanım (proje klasöründen):
    python deneyler/clip/bitki_turu_testi.py
    python deneyler/clip/bitki_turu_testi.py --ornek 40      (hızlı deneme)
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

KOK = Path(__file__).resolve().parents[2]
CIKTI = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

from src import config as ayar_modulu  # noqa: E402
from src.preprocessing import KareyeTamamla  # noqa: E402

MODEL_ADI = "ViT-B/32"

# bitki kimliği -> (tür anahtarı, İngilizce ad). CLIP İngilizce metinle daha iyi çalışır.
BITKILER = {
    "asma": ("asma", "grape"),
    "kahve": ("kahve", "coffee"),
    "narenciye": ("narenciye", "citrus"),
    "domates": ("domates", "tomato"),
    "domates_hastalik": ("domates", "tomato"),
    "patlican": ("patlican", "eggplant"),
    "kis_kabagi": ("kis_kabagi", "winter squash"),
    "kudret_nari": ("kudret_nari", "bitter melon"),
    "lif_kabagi": ("lif_kabagi", "sponge gourd"),
    "yilan_kabagi": ("yilan_kabagi", "snake gourd"),
    "su_kabagi": ("su_kabagi", "bottle gourd"),
    "salatalik": ("salatalik", "cucumber"),
    "mango": ("mango", "mango"),
    "zeytin": ("zeytin", "olive"),
    "cilek": ("cilek", "strawberry"),
    "cay": ("cay", "tea"),
}
SABLONLAR = [
    "a photo of a {} leaf.",
    "a close-up photo of a healthy or diseased {} leaf.",
    "a {} plant leaf.",
]


def wilson(dogru, toplam, z=1.96):
    p = dogru / toplam
    payda = 1 + z * z / toplam
    merkez = (p + z * z / (2 * toplam)) / payda
    yari = z * math.sqrt(p * (1 - p) / toplam + z * z / (4 * toplam * toplam)) / payda
    return merkez - yari, merkez + yari


class GoruntuVeri(torch.utils.data.Dataset):
    def __init__(self, ogeler, onisle):
        self.ogeler, self.onisle = ogeler, onisle

    def __len__(self):
        return len(self.ogeler)

    def __getitem__(self, i):
        yol, dolgu = self.ogeler[i]
        with Image.open(yol) as g:
            g = g.convert("RGB")
            return self.onisle(KareyeTamamla(dolgu=dolgu)(g))


def ornekle(a):
    """Her bitkinin test bölümünden rastgele en fazla a.ornek görüntü: [(yol, dolgu, tür, bitki)]"""
    rng = np.random.default_rng(a.tohum)
    ogeler, atlanan = [], []
    for bitki, (tur, _) in BITKILER.items():
        try:
            cfg = ayar_modulu.yukle(KOK / "configs" / f"{bitki}.yaml")
            tablo = pd.read_csv(KOK / cfg.split_csv, encoding="utf-8-sig")
            test = tablo[tablo[cfg.split_column] == cfg.test_split_name]
            if len(test) == 0:
                raise ValueError("test bölümü boş")
            idx = rng.choice(len(test), min(a.ornek, len(test)), replace=False)
            for i in idx:
                yol = KOK / test.iloc[i][cfg.raw_image_column]
                ogeler.append((yol, cfg.preprocessing["pad_color"], tur, bitki))
        except Exception as e:  # noqa: BLE001  (bir bitki bozuksa diğerleri yine de ölçülsün)
            atlanan.append((bitki, str(e)))
    return ogeler, atlanan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ornek", type=int, default=120, help="her bitkiden en fazla N test görüntüsü")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cihaz", default=None)
    a = ap.parse_args()

    import clip  # noqa: E402

    cihaz = a.cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
    model, onisle = clip.load(MODEL_ADI, device=cihaz, download_root=str(Path.home() / ".cache" / "clip"))
    model.eval()
    print(f"CLIP {MODEL_ADI} yüklendi | cihaz: {cihaz}")

    ogeler, atlanan = ornekle(a)
    for bitki, neden in atlanan:
        print(f"  atlandı: {bitki} ({neden})")
    turler = list(dict.fromkeys(BITKILER[b][0] for b in BITKILER if b not in {x for x, _ in atlanan}))
    ingilizce = {BITKILER[b][0]: BITKILER[b][1] for b in BITKILER}
    print(f"{len(ogeler)} görüntü, {len(turler)} tür: {', '.join(turler)}")

    # Metin gömmeleri: her tür için şablonların ortalaması
    with torch.no_grad():
        metin = []
        for tur in turler:
            tok = clip.tokenize([s.format(ingilizce[tur]) for s in SABLONLAR]).to(cihaz)
            e = model.encode_text(tok).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            metin.append(e / e.norm())
        metin = torch.stack(metin)

        yukleyici = torch.utils.data.DataLoader(
            GoruntuVeri([(y, d) for y, d, _, _ in ogeler], onisle), batch_size=a.batch, shuffle=False, num_workers=0)
        parcalar = []
        for sira, x in enumerate(yukleyici):
            x = x.to(cihaz)
            if cihaz == "cuda":
                x = x.half()
            e = model.encode_image(x).float()
            parcalar.append(e / e.norm(dim=-1, keepdim=True))
            if (sira + 1) % 10 == 0:
                print(f"  {min((sira + 1) * a.batch, len(ogeler))}/{len(ogeler)} görüntü")
        gomme = torch.cat(parcalar)
        olasilik = torch.softmax(100.0 * gomme @ metin.T, dim=1).cpu().numpy()

    gercek = np.array([turler.index(t) for _, _, t, _ in ogeler])
    sirali = np.argsort(-olasilik, axis=1)
    ilk = sirali[:, 0]
    guven = olasilik[np.arange(len(ilk)), ilk]
    dogru = ilk == gercek
    ilk3 = (sirali[:, :3] == gercek[:, None]).any(axis=1)

    alt, ust = wilson(int(dogru.sum()), len(dogru))
    print(f"\nGENEL: ilk tahmin doğruluğu %{dogru.mean() * 100:.1f} (%95 aralık %{alt * 100:.1f}-%{ust * 100:.1f}) | "
          f"ilk-3 içinde %{ilk3.mean() * 100:.1f} | n={len(dogru)}")

    satirlar = []
    for i, tur in enumerate(turler):
        m = gercek == i
        if not m.any():
            continue
        yanlis = pd.Series([turler[j] for j in ilk[m & ~dogru]]).value_counts()
        satirlar.append({"tur": tur, "n": int(m.sum()), "dogruluk": round(float(dogru[m].mean()), 3),
                         "en_cok_karistirilan": ", ".join(f"{k}({v})" for k, v in yanlis.head(2).items())})
    sonuc = pd.DataFrame(satirlar).sort_values("dogruluk")
    print("\nTÜR BAZLI (zayıftan güçlüye):")
    print(sonuc.to_string(index=False))

    print("\nGÜVEN EŞİĞİ (router 'emin değilim' diyebilsin diye):")
    for esik in (0.5, 0.7, 0.9):
        m = guven >= esik
        if m.any():
            print(f"  güven >= {esik:.1f}: fotoğrafların %{m.mean() * 100:.0f}'inde karar, doğruluk %{dogru[m].mean() * 100:.1f}")

    karisiklik = pd.crosstab(pd.Series([turler[i] for i in gercek], name="gercek"),
                             pd.Series([turler[i] for i in ilk], name="tahmin"))
    sonuc.to_csv(CIKTI / "bitki_turu_sonuc.csv", index=False, encoding="utf-8-sig")
    karisiklik.to_csv(CIKTI / "bitki_turu_karisiklik.csv", encoding="utf-8-sig")
    print(f"\nYazıldı: {CIKTI / 'bitki_turu_sonuc.csv'} ve bitki_turu_karisiklik.csv")


if __name__ == "__main__":
    main()
