"""CLIP özellikleri + lojistik regresyon ile BİTKİ TÜRÜ tanıma (router fizibilitesi, EĞİTİMLİ).

bitki_turu_testi.py eğitimsiz (zero-shot) idi ve işe yaramadı. Burada sınıflar bitki türleridir ve her bitkinin kendi
sızıntısız bölmesinin EĞİTİM kısmı kullanılır; C yalnızca DOĞRULAMA kümesinden seçilir; test kümesine bir kez bakılır.

Ek kontrol (kısayol riski): her bitki ayrı bir veri setinden geldiği için model "bitkiyi" değil "veri setinin tarzını" öğrenmiş
olabilir. Bunu görmek için domates iki ayrı veri setinden (domates = OLID, domates_hastalik = Taiwan) geliyor:
model YALNIZCA OLID domatesiyle eğitilip domates_hastalik test fotoğraflarında denenir. Yüksekse tür bilgisi veri setinden
bağımsız taşınıyor demektir; düşükse kısayol riski büyüktür.

Önbellek: clip_karsilastirma.py ile aynıdır (deneyler/clip/onbellek). Daha önce hesaplanan bitkiler yeniden hesaplanmaz.

Kullanım (proje klasöründen):
    python deneyler/clip/bitki_turu_egitimli.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_karsilastirma as ck  # noqa: E402
from bitki_turu_testi import BITKILER  # noqa: E402

C_DEGERLERI = [0.1, 1.0, 10.0, 100.0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--yeniden", action="store_true", help="önbelleği yok say")
    a = ap.parse_args()

    import clip  # noqa: E402

    cihaz = a.cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
    model, onisle = clip.load(ck.MODEL_ADI, device=cihaz, download_root=str(Path.home() / ".cache" / "clip"))
    model.eval()
    print(f"CLIP {ck.MODEL_ADI} yüklendi | cihaz: {cihaz}")

    gomme_listesi, tur_listesi, bitki_listesi, bolum_listesi = [], [], [], []
    for bitki, (tur, _) in BITKILER.items():
        try:
            cfg = ck.ayar_modulu.yukle(ck.KOK / "configs" / f"{bitki}.yaml")
            tablo = pd.read_csv(ck.KOK / cfg.split_csv, encoding="utf-8-sig")
            yollar = [ck.KOK / p for p in tablo[cfg.raw_image_column]]
            t0 = time.time()
            g, onbellekten = ck.gommeleri_al(bitki, yollar, cfg.preprocessing["pad_color"], model, onisle, cihaz,
                                            a.batch, a.yeniden)
        except Exception as e:  # noqa: BLE001
            print(f"  atlandı: {bitki} ({e})")
            continue
        ad = {cfg.train_split_name: "egitim", cfg.validation_split_name: "dogrulama", cfg.test_split_name: "test"}
        gomme_listesi.append(g)
        tur_listesi += [tur] * len(g)
        bitki_listesi += [bitki] * len(g)
        bolum_listesi += [ad.get(b, "?") for b in tablo[cfg.split_column]]
        print(f"  {bitki}: {len(g)} görüntü ({'önbellekten' if onbellekten else f'hesaplandı, {time.time() - t0:.0f} sn'})")

    G = np.concatenate(gomme_listesi)
    turler = list(dict.fromkeys(tur_listesi))
    y = np.array([turler.index(t) for t in tur_listesi])
    bitki_dizi = np.array(bitki_listesi)
    bolum = np.array(bolum_listesi)
    egit, dog, test = (np.where(bolum == b)[0] for b in ("egitim", "dogrulama", "test"))
    print(f"\n{len(G)} görüntü, {len(turler)} tür | eğitim {len(egit)}, doğrulama {len(dog)}, test {len(test)}")

    en_iyi = None
    for c in C_DEGERLERI:
        lr = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        lr.fit(G[egit], y[egit])
        kayip = log_loss(y[dog], lr.predict_proba(G[dog]), labels=lr.classes_)
        dogruluk = float((lr.predict(G[dog]) == y[dog]).mean())
        print(f"  C={c}: doğrulama kaybı {kayip:.3f}, doğruluk %{dogruluk * 100:.1f}")
        if en_iyi is None or kayip < en_iyi[0]:
            en_iyi = (kayip, c, lr, dogruluk)
    kayip, c, lr, dog_dogruluk = en_iyi
    print(f"seçilen C={c} (doğrulama doğruluğu %{dog_dogruluk * 100:.1f})")

    olasilik = lr.predict_proba(G[test])
    ilk = olasilik.argmax(1)
    guven = olasilik.max(1)
    dogru = ilk == y[test]
    alt, ust = ck.wilson(int(dogru.sum()), len(dogru))
    print(f"\nGENEL TEST: bitki türü doğruluğu %{dogru.mean() * 100:.1f} (%95 aralık %{alt * 100:.1f}-%{ust * 100:.1f}) | n={len(dogru)}")

    satirlar = []
    for i, tur in enumerate(turler):
        m = y[test] == i
        if not m.any():
            continue
        yanlis = pd.Series([turler[j] for j in ilk[m & ~dogru]]).value_counts()
        satirlar.append({"tur": tur, "n": int(m.sum()), "dogruluk": round(float(dogru[m].mean()), 3),
                         "en_cok_karistirilan": ", ".join(f"{k}({v})" for k, v in yanlis.head(2).items())})
    sonuc = pd.DataFrame(satirlar).sort_values("dogruluk")
    print(f"macro (tür başına ortalama) doğruluk: %{sonuc['dogruluk'].mean() * 100:.1f}")
    print("\nTÜR BAZLI (zayıftan güçlüye):")
    print(sonuc.to_string(index=False))

    print("\nGÜVEN EŞİĞİ (router 'emin değilim' diyebilsin diye):")
    for esik in (0.5, 0.7, 0.9, 0.95):
        m = guven >= esik
        if m.any():
            print(f"  güven >= {esik:.2f}: fotoğrafların %{m.mean() * 100:.0f}'inde karar, doğruluk %{dogru[m].mean() * 100:.1f}")

    # --- Kısayol kontrolü: domates yalnızca OLID'den öğrenilir, domates_hastalik (Taiwan) test edilir ---
    if "domates" in turler and (bitki_dizi == "domates_hastalik").any():
        dom = turler.index("domates")
        egit2 = egit[bitki_dizi[egit] != "domates_hastalik"]
        dog2 = dog[bitki_dizi[dog] != "domates_hastalik"]
        lr2 = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(G[egit2], y[egit2])
        hedef = test[bitki_dizi[test] == "domates_hastalik"]
        tahmin = lr2.predict(G[hedef])
        d = int((tahmin == dom).sum())
        a2, u2 = ck.wilson(d, len(hedef))
        print(f"\nKISAYOL KONTROLÜ (model domates_hastalik'i HİÇ görmedi, domatesi yalnızca OLID'den biliyor):")
        print(f"  domates_hastalik test fotoğraflarından %{d / len(hedef) * 100:.1f}'i 'domates' bulundu "
              f"({d}/{len(hedef)}, %95 aralık %{a2 * 100:.1f}-%{u2 * 100:.1f})")
        yanlis = pd.Series([turler[j] for j in tahmin[tahmin != dom]]).value_counts()
        if len(yanlis):
            print("  yanlış bulunanlar:", ", ".join(f"{k}({v})" for k, v in yanlis.head(4).items()))
        del dog2

    karisiklik = pd.crosstab(pd.Series([turler[i] for i in y[test]], name="gercek"),
                             pd.Series([turler[i] for i in ilk], name="tahmin"))
    sonuc.to_csv(ck.CIKTI_KLASORU / "bitki_turu_egitimli_sonuc.csv", index=False, encoding="utf-8-sig")
    karisiklik.to_csv(ck.CIKTI_KLASORU / "bitki_turu_egitimli_karisiklik.csv", encoding="utf-8-sig")
    print(f"\nYazıldı: {ck.CIKTI_KLASORU / 'bitki_turu_egitimli_sonuc.csv'} ve bitki_turu_egitimli_karisiklik.csv")


if __name__ == "__main__":
    main()
