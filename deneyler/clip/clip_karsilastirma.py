"""CLIP (ViT-B/32) görüntü özellikleri + lojistik regresyon, ResNet18 ile AYNI gruplu bölmelerde karşılaştırma.

Bu bir DENEYDİR (üretim modeli değil). TÜBİTAK önerisindeki yöntemi (CLIP özellik çıkarımı + lojistik regresyon) bizim
sızıntısız bölmelerimizle ölçer ve kayıttaki ResNet18 test sonucuyla yan yana koyar.

Kurallar (projenin diğer kuralları gibi):
- Bölme tablosu (CSV) değiştirilmez; eğitim/doğrulama/test aynıdır.
- Lojistik regresyonun düzenleme gücü (C) YALNIZCA doğrulama kümesinden seçilir.
- Test kümesine tek seferde bakılır. `--deneme` bayrağıyla test kümesi HİÇ okunmaz (yalnızca kod denemesi için, doğrulama sonucu verir).
- Görüntüler, ResNet18'in kullandığı gibi önce kareye tamamlanır (config'teki dolgu rengiyle), sonra CLIP ön işlemesinden geçer.

Kullanım (proje klasöründen):
    python deneyler/clip/clip_karsilastirma.py --bitkiler zeytin cilek --deneme --ornek 64
    python deneyler/clip/clip_karsilastirma.py --bitkiler zeytin cilek mango
    python deneyler/clip/clip_karsilastirma.py --bitkiler hepsi
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK))

from src import config as ayar_modulu  # noqa: E402
from src.preprocessing import KareyeTamamla  # noqa: E402

CIKTI_KLASORU = KOK / "deneyler" / "clip"
ONBELLEK = CIKTI_KLASORU / "onbellek"
MODEL_ADI = "ViT-B/32"
C_DEGERLERI = [0.1, 1.0, 10.0, 100.0]
HARIC = {"mango_gun_deneyi"}  # deney modeli, karşılaştırmaya girmez


def wilson(dogru, toplam, z=1.96):
    p = dogru / toplam
    payda = 1 + z * z / toplam
    merkez = (p + z * z / (2 * toplam)) / payda
    yari = z * math.sqrt(p * (1 - p) / toplam + z * z / (4 * toplam * toplam)) / payda
    return merkez - yari, merkez + yari


class GoruntuVeri(torch.utils.data.Dataset):
    def __init__(self, yollar, onisle, dolgu):
        self.yollar, self.onisle, self.kare = yollar, onisle, KareyeTamamla(dolgu=dolgu)

    def __len__(self):
        return len(self.yollar)

    def __getitem__(self, i):
        with Image.open(self.yollar[i]) as g:
            g = g.convert("RGB")
            return self.onisle(self.kare(g))


def gommeleri_al(bitki, yollar, dolgu, model, onisle, cihaz, batch, yeniden):
    """Görüntü gömmelerini hesaplar ya da önbellekten okur (önbellek yollar listesiyle eşleşirse)."""
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    onbellek = ONBELLEK / f"{bitki}_{MODEL_ADI.replace('/', '-')}.npz"
    anahtar = np.array([str(y) for y in yollar])
    if onbellek.exists() and not yeniden:
        d = np.load(onbellek, allow_pickle=False)
        if len(d["yollar"]) == len(anahtar) and (d["yollar"] == anahtar).all():
            return d["gomme"].astype(np.float32), True

    veri = GoruntuVeri(yollar, onisle, dolgu)
    yukleyici = torch.utils.data.DataLoader(veri, batch_size=batch, shuffle=False, num_workers=0)
    parcalar = []
    with torch.no_grad():
        for sira, x in enumerate(yukleyici):
            x = x.to(cihaz)
            if cihaz == "cuda":
                x = x.half()
            e = model.encode_image(x).float()
            e = e / e.norm(dim=-1, keepdim=True)
            parcalar.append(e.cpu().numpy())
            if (sira + 1) % 20 == 0:
                print(f"    {bitki}: {min((sira + 1) * batch, len(yollar))}/{len(yollar)} görüntü")
    gomme = np.concatenate(parcalar)
    # Yalnızca tam çalıştırmalarda (örnek sınırı yokken) kaydedilir; çağıran karar verir
    np.savez_compressed(onbellek, yollar=anahtar, gomme=gomme.astype(np.float16))
    return gomme, False


def resnet_kaydi(kayit, bitki):
    """Kayıttaki ResNet18 test sonucu: önce 'ilk-model' / 'legacy-v1', yoksa en yeni kayıt."""
    adaylar = [m for m in kayit["models"] if m["plant_id"] == bitki and m.get("test_accuracy") is not None]
    if not adaylar:
        return None
    tercih = [m for m in adaylar if m["model_version"].endswith("ilk-model") or m["model_version"] == "legacy-v1"]
    return sorted(tercih or adaylar, key=lambda m: m["created_at"])[-1]


def bitki_calistir(bitki, a, model, onisle, cihaz, kayit):
    yaml_yolu = KOK / "configs" / f"{bitki}.yaml"
    cfg = ayar_modulu.yukle(yaml_yolu)
    tablo = pd.read_csv(KOK / cfg.split_csv, encoding="utf-8-sig")
    sinif_bilgisi = json.loads((KOK / cfg.class_info_json).read_text(encoding="utf-8"))
    sinif_adlari = [sinif_bilgisi["turkce_sinif_adlari"][s] for s in sinif_bilgisi["sinif_listesi"]]
    yollar = [KOK / p for p in tablo[cfg.raw_image_column]]
    y = tablo[cfg.label_column].to_numpy()
    bolum = tablo[cfg.split_column].to_numpy()

    maske = {
        "egitim": bolum == cfg.train_split_name,
        "dogrulama": bolum == cfg.validation_split_name,
        "test": bolum == cfg.test_split_name,
    }
    if a.ornek:
        # Hızlı kod denemesi: her bölümden en fazla N görüntü (sınıf dağılımı korunmaz, yalnızca duman testi)
        rng = np.random.default_rng(0)
        secilen = np.zeros(len(tablo), dtype=bool)
        for m in maske.values():
            idx = np.where(m)[0]
            secilen[rng.choice(idx, min(a.ornek, len(idx)), replace=False)] = True
        tum_idx = np.where(secilen)[0]
    else:
        tum_idx = np.arange(len(tablo))

    dolgu = cfg.preprocessing["pad_color"]
    t0 = time.time()
    g, onbellekten = gommeleri_al(
        f"{bitki}{'_ornek' if a.ornek else ''}", [yollar[i] for i in tum_idx], dolgu,
        model, onisle, cihaz, a.batch, a.yeniden,
    )
    print(f"  gömmeler {'önbellekten' if onbellekten else 'hesaplandı'}: {g.shape} ({time.time() - t0:.0f} sn)")

    yerel = {k: np.where(m[tum_idx])[0] for k, m in maske.items()}
    yy = y[tum_idx]
    egit, dog = yerel["egitim"], yerel["dogrulama"]
    if len(set(yy[egit])) < 2 or len(dog) == 0:
        print("  UYARI: eğitim/doğrulamada yeterli sınıf yok (örnek çok küçük); atlandı")
        return None

    en_iyi = None
    for c in C_DEGERLERI:
        lr = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        lr.fit(g[egit], yy[egit])
        p = lr.predict_proba(g[dog])
        # log_loss için tüm sınıfları ver (örnekte eksik sınıf olabilir)
        kayip = log_loss(yy[dog], p, labels=lr.classes_)
        dogruluk = float((lr.predict(g[dog]) == yy[dog]).mean())
        if en_iyi is None or kayip < en_iyi[0]:
            en_iyi = (kayip, c, lr, dogruluk)
    kayip, c, lr, dog_dogruluk = en_iyi
    print(f"  seçilen C={c} (doğrulama kaybı {kayip:.3f}, doğrulama doğruluğu %{dog_dogruluk * 100:.1f})")

    satir = {"bitki": bitki, "egitim": len(egit), "dogrulama": len(dog), "sinif": len(sinif_adlari),
             "secilen_C": c, "clip_dogrulama_dogrulugu": round(dog_dogruluk, 4)}
    kayit_resnet = resnet_kaydi(kayit, bitki)
    if kayit_resnet:
        satir["resnet18_surum"] = kayit_resnet["model_version"]
        satir["resnet18_test_dogrulugu"] = round(float(kayit_resnet["test_accuracy"]), 4)
        satir["resnet18_validation"] = round(float(kayit_resnet["validation_accuracy"]), 4)

    if a.deneme:
        print("  --deneme: test kümesine BAKILMADI")
        return satir

    test = yerel["test"]
    tahmin = lr.predict(g[test])
    dogru = int((tahmin == yy[test]).sum())
    alt, ust = wilson(dogru, len(test))
    satir.update({"test": len(test), "clip_test_dogrulugu": round(dogru / len(test), 4),
                  "clip_ga_alt": round(alt, 4), "clip_ga_ust": round(ust, 4)})
    sinif_sonuc = []
    for s, ad in enumerate(sinif_adlari):
        m = yy[test] == s
        sinif_sonuc.append({"sinif": ad, "destek": int(m.sum()),
                            "clip_dogru": int((tahmin[m] == s).sum()) if m.any() else 0})
    pd.DataFrame(sinif_sonuc).to_csv(CIKTI_KLASORU / f"sinif_{bitki}.csv", index=False, encoding="utf-8-sig")
    return satir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bitkiler", nargs="+", required=True, help="bitki kimlikleri ya da 'hepsi'")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cihaz", default=None, help="cuda veya cpu (varsayılan: varsa cuda)")
    ap.add_argument("--ornek", type=int, default=0, help="hızlı deneme: her bölümden en fazla N görüntü")
    ap.add_argument("--deneme", action="store_true", help="test kümesine HİÇ bakma (yalnızca kod denemesi)")
    ap.add_argument("--yeniden", action="store_true", help="önbelleği yok say, gömmeleri yeniden hesapla")
    a = ap.parse_args()
    if a.ornek and not a.deneme:
        ap.error("--ornek yalnızca --deneme ile kullanılabilir (küçük örnekte test sonucu raporlanmaz)")

    import clip  # noqa: E402  (OpenAI resmî paketi; ağırlıklar kendi adresinden indirilir)

    kayit = json.loads((KOK / "model_registry.json").read_text(encoding="utf-8"))
    if a.bitkiler == ["hepsi"]:
        bitkiler = sorted({m["plant_id"] for m in kayit["models"]} - HARIC)
    else:
        bitkiler = a.bitkiler

    cihaz = a.cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
    model, onisle = clip.load(MODEL_ADI, device=cihaz, download_root=str(Path.home() / ".cache" / "clip"))
    model.eval()
    print(f"CLIP {MODEL_ADI} yüklendi | cihaz: {cihaz}")

    satirlar = []
    for bitki in bitkiler:
        print(f"== {bitki}")
        try:
            s = bitki_calistir(bitki, a, model, onisle, cihaz, kayit)
        except FileNotFoundError as e:
            print("  atlandı (dosya yok):", e)
            continue
        if s:
            satirlar.append(s)

    if satirlar and not a.ornek:
        cikti = CIKTI_KLASORU / ("sonuclar_deneme.csv" if a.deneme else "sonuclar.csv")
        yeni = pd.DataFrame(satirlar)
        if cikti.exists() and not a.deneme:
            eski = pd.read_csv(cikti, encoding="utf-8-sig")
            yeni = pd.concat([eski[~eski["bitki"].isin(yeni["bitki"])], yeni], ignore_index=True)
        yeni.to_csv(cikti, index=False, encoding="utf-8-sig")
        print("\nYazıldı:", cikti)
    if satirlar:
        sutunlar = [c for c in ("bitki", "secilen_C", "clip_dogrulama_dogrulugu", "clip_test_dogrulugu", "resnet18_test_dogrulugu")
                    if c in pd.DataFrame(satirlar).columns]
        print(pd.DataFrame(satirlar)[sutunlar].to_string(index=False))


if __name__ == "__main__":
    main()
