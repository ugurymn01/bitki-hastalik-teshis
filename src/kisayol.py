"""Kısayol (shortcut) testi: model hastalığı değil çekim koşulunu öğrenebilir mi?

Fikir: yaprağın hastalığıyla ilgisi OLMAYAN bilgiyle sınıflar ayrılabiliyor mu? Bunun için çok basit bir
sınıflandırıcı (rastgele orman) yalnızca birkaç genel sayıyla eğitilir ve iki ayrı küme denenir:

1. KÖŞE (arka plan) sayıları: görüntünün dört köşesindeki küçük karelerin parlaklık/renk özeti. Yaprak köşelere
   nadiren ulaşır; hastalık arka planın rengini değiştirmez. Bu sayılarla sınıflar şansın çok üzerinde ayrışıyorsa,
   sınıflar farklı koşullarda (ay, ışık, telefon, zemin, işleme yolu) çekilmiş demektir. RİSK bu sonuçtan çıkar.
2. TÜM GÖRÜNTÜ sayıları: yaprağı da içerir. Burada ayrışma kısmen MEŞRU olabilir (hastalıklı yaprak gerçekten
   daha sarı/kahverengidir). Yalnızca bilgi için raporlanır.

Sonuç bir kesinlik değil bir risk göstergesidir. Ek olarak EXIF çekim tarihleri varsa sınıfların hangi aylarda
çekildiği ve metadata eksikliğinin sınıfa bağlı olup olmadığı raporlanır.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

_TEMEL = ["gri_ortalama", "gri_std", "koyu_disi_oran", "acik_oran", "kirmizi", "yesil", "mavi", "doygunluk"]
OZELLIK_ADLARI = [f"tum_{a}" for a in _TEMEL] + [f"kenar_{a}" for a in _TEMEL]
KOSE_ORANI = 0.12                        # her köşe karesinin kenar uzunluğu (kısa kenarın oranı)
YUKSEK_FARK, ORTA_FARK = 0.25, 0.15      # genel: dengeli doğruluk - şans düzeyi (kenar sayılarıyla)
YUKSEK_CIFT, ORTA_CIFT = 0.90, 0.80      # iki sınıf arası dengeli doğruluk (kenar sayılarıyla)
_ONBELLEK: dict = {}


def _anahtar(yol) -> tuple:
    d = Path(yol).stat()
    return (str(yol), d.st_mtime_ns, d.st_size)


def _ozet(rgb: np.ndarray, hsv: np.ndarray, maske: np.ndarray | None = None) -> list[float]:
    if maske is not None:
        rgb, hsv = rgb[maske], hsv[maske]
    else:
        rgb, hsv = rgb.reshape(-1, 3), hsv.reshape(-1, 3)
    gri = rgb.mean(axis=1)
    return [float(gri.mean()), float(gri.std()), float((gri > 40).mean()), float((gri > 215).mean()),
            float(rgb[:, 0].mean()), float(rgb[:, 1].mean()), float(rgb[:, 2].mean()), float(hsv[:, 1].mean())]


def ozellik_cikar(yol: str | Path) -> np.ndarray:
    """16 sayı: tüm görüntü için 8 + yalnızca dört köşe karesi (arka plan) için 8."""
    with Image.open(yol) as g:
        g.draft("RGB", (384, 384))  # büyük JPEG'leri hızlı çöz
        g = g.convert("RGB")
        g.thumbnail((384, 384))
        rgb = np.asarray(g, dtype=np.float32)
        hsv = np.asarray(g.convert("HSV"), dtype=np.float32)
    h, w = rgb.shape[:2]
    k = max(4, int(round(min(h, w) * KOSE_ORANI)))
    kenar = np.zeros((h, w), dtype=bool)  # dört köşe karesi (arka plan)
    kenar[:k, :k] = kenar[:k, -k:] = kenar[-k:, :k] = kenar[-k:, -k:] = True
    return np.array(_ozet(rgb, hsv) + _ozet(rgb, hsv, kenar), dtype=np.float32)


def ozellikleri_hesapla(yollar: list) -> np.ndarray:
    cikti = []
    for yol in yollar:
        anahtar = _anahtar(yol)
        if anahtar not in _ONBELLEK:
            _ONBELLEK[anahtar] = ozellik_cikar(yol)
        cikti.append(_ONBELLEK[anahtar])
    return np.stack(cikti)


def exif_bilgisi(yol: str | Path) -> tuple[str | None, str | None]:
    """(çekim tarihi 'YYYY-MM-DD' veya None, kamera modeli veya None)."""
    try:
        with Image.open(yol) as g:
            ex = g.getexif()
            tarih = ex.get(306)
            if not tarih:
                try:
                    tarih = ex.get_ifd(0x8769).get(36867)
                except Exception:  # noqa: BLE001 - bozuk EXIF bloğu
                    tarih = None
            model = ex.get(272)
    except OSError:
        return None, None
    if tarih:
        tarih = str(tarih)[:10].replace(":", "-")
    return (tarih or None), (str(model) if model else None)


def _tahmin(X, y, gruplar, tohum, agac=200):
    """Çapraz doğrulamalı tahmin; grup bilgisi varsa aynı grup hiçbir zaman hem eğitimde hem testte olmaz."""
    _, sayilar = np.unique(y, return_counts=True)
    n = int(max(2, min(5, sayilar.min())))
    model = RandomForestClassifier(agac, random_state=tohum, class_weight="balanced", n_jobs=-1)
    if gruplar is not None:
        cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=tohum)
        return cross_val_predict(model, X, y, cv=cv, groups=gruplar)
    return cross_val_predict(model, X, y, cv=StratifiedKFold(n, shuffle=True, random_state=tohum))


def _risk(fark: float) -> str:
    return "yüksek" if fark >= YUKSEK_FARK else ("orta" if fark >= ORTA_FARK else "düşük")


def _risk_cift(ba: float) -> str:
    return "yüksek" if ba >= YUKSEK_CIFT else ("orta" if ba >= ORTA_CIFT else "düşük")


def _genel(X, y, g, tohum, sans):
    tahmin = _tahmin(X, y, g, tohum)
    bal = float(balanced_accuracy_score(y, tahmin))
    return tahmin, {"dogruluk": float(accuracy_score(y, tahmin)), "dengeli_dogruluk": bal,
                    "fark": bal - sans, "risk": _risk(bal - sans)}


def kisayol_testi(yollar: list, etiketler: list, gruplar: list | None = None, tohum: int = 0,
                  exif: bool = True, en_az_ornek: int = 6) -> dict:
    """Sınıfların, yaprağa değil çekim koşuluna bakan basit sayılarla ayrılabilirliğini ölçer.

    yollar/etiketler (ve varsa gruplar) aynı uzunlukta olmalı. Döndürülen sözlük JSON'a yazılabilir
    (`_cift_tablosu` anahtarı hariç: önce rapor_yaz ile ayrılmalı).
    """
    yollar = [str(y) for y in yollar]
    etiketler = np.asarray([str(e) for e in etiketler])
    gruplar_dizi = np.asarray(gruplar) if gruplar is not None else None
    if len(yollar) != len(etiketler):
        raise ValueError("yollar ve etiketler aynı uzunlukta olmalı.")

    adlar, sayilar = np.unique(etiketler, return_counts=True)
    kucuk = [a for a, s in zip(adlar, sayilar) if s < en_az_ornek]
    uyarilar = []
    if kucuk:
        uyarilar.append(f"Örneği {en_az_ornek}'dan az olan sınıflar teste alınmadı: {kucuk}")
    secim = ~np.isin(etiketler, kucuk)
    if len(set(etiketler[secim])) < 2:
        raise ValueError("Kısayol testi için yeterli örneği olan en az 2 sınıf gerekli.")

    yollar_s = [y for y, s in zip(yollar, secim) if s]
    y = etiketler[secim]
    g = gruplar_dizi[secim] if gruplar_dizi is not None else None
    X = ozellikleri_hesapla(yollar_s)
    X_tum, X_kenar = X[:, :len(_TEMEL)], X[:, len(_TEMEL):]

    siniflar = sorted(set(y))
    sans = 1.0 / len(siniflar)
    tah_kenar, kenar = _genel(X_kenar, y, g, tohum, sans)
    _, tum = _genel(X_tum, y, g, tohum, sans)
    genel = {
        "ornek_sayisi": int(len(y)), "sinif_sayisi": len(siniflar), "sans_duzeyi": sans,
        "cogunluk_sinifi_orani": float(max(np.unique(y, return_counts=True)[1]) / len(y)),
        "kenar": kenar, "tum_goruntu": tum,
        # Risk YALNIZCA kenar (arka plan) sonucundan çıkar; tüm görüntü sonucu meşru sinyal içerebilir.
        "dengeli_dogruluk": kenar["dengeli_dogruluk"], "fark": kenar["fark"], "risk": kenar["risk"],
        "grup_duyarli": g is not None,
    }
    recall = recall_score(y, tah_kenar, labels=siniflar, average=None, zero_division=0)
    sinif_tablosu = [{"sinif": s, "destek": int((y == s).sum()), "recall_yalniz_kenar_sayilariyla": float(r)}
                     for s, r in zip(siniflar, recall)]

    satirlar = []
    for i, a in enumerate(siniflar):
        for b in siniflar[i + 1:]:
            m = np.isin(y, [a, b])
            gm = g[m] if g is not None else None
            ba_k = float(balanced_accuracy_score(y[m], _tahmin(X_kenar[m], y[m], gm, tohum, agac=100)))
            ba_t = float(balanced_accuracy_score(y[m], _tahmin(X_tum[m], y[m], gm, tohum, agac=100)))
            na, nb = int((y == a).sum()), int((y == b).sum())
            satirlar.append({
                "sinif_a": a, "sinif_b": b, "n_a": na, "n_b": nb,
                "dengeli_dogruluk": ba_k, "dengeli_dogruluk_tum_goruntu": ba_t, "risk": _risk_cift(ba_k),
                "not": "küçük örnek: sonuç gürültülü" if min(na, nb) < 30 else ""})
    cift_tablosu = pd.DataFrame(satirlar).sort_values("dengeli_dogruluk", ascending=False).reset_index(drop=True)

    sonuc = {
        "genel": genel, "sinif_bazli": sinif_tablosu,
        "yuksek_riskli_cift_sayisi": int((cift_tablosu["risk"] == "yüksek").sum()),
        "en_ayrisan_ciftler": cift_tablosu.head(8).to_dict(orient="records"),
        "ozellikler": OZELLIK_ADLARI, "uyarilar": uyarilar,
        "yorum": _yorum(genel, cift_tablosu),
    }
    if exif:
        sonuc["oturum_analizi"] = _oturum_analizi(yollar_s, y)
    sonuc["_cift_tablosu"] = cift_tablosu
    return sonuc


def _oturum_analizi(yollar: list, etiketler: np.ndarray) -> dict:
    """Çekim ayı dağılımı, metadata eksikliği ve ayrık dönemlerde çekilmiş sınıf çiftleri."""
    satirlar = [(e, *exif_bilgisi(y)) for y, e in zip(yollar, etiketler)]
    df = pd.DataFrame(satirlar, columns=["sinif", "tarih", "model"])
    df["ay"] = df["tarih"].str[:7]
    sonuc = {"tarihi_olan_goruntu": int(df["tarih"].notna().sum()), "toplam": int(len(df))}
    if df["tarih"].notna().sum() == 0:
        sonuc["not"] = "EXIF çekim tarihi yok; oturum analizi yapılamadı."
        return sonuc
    sonuc["aylar_sinif_bazli"] = {
        s: {str(k): int(v) for k, v in grup["ay"].value_counts().sort_index().items()}
        for s, grup in df.groupby("sinif")}
    sonuc["metadata_eksik_oran_sinif_bazli"] = {
        s: float(grup["model"].isna().mean()) for s, grup in df.groupby("sinif")}
    aylar = {s: set(grup["ay"].dropna()) for s, grup in df.groupby("sinif")}
    dated = {s: int(grup["ay"].notna().sum()) for s, grup in df.groupby("sinif")}
    ayrik = []
    adlar = sorted(aylar)
    for i, a in enumerate(adlar):
        for b in adlar[i + 1:]:
            if dated[a] >= 10 and dated[b] >= 10 and aylar[a] and aylar[b] and not (aylar[a] & aylar[b]):
                ayrik.append({"sinif_a": a, "sinif_b": b, "aylar_a": sorted(aylar[a]), "aylar_b": sorted(aylar[b])})
    sonuc["ayrik_donemli_ciftler"] = ayrik
    oranlar = list(sonuc["metadata_eksik_oran_sinif_bazli"].values())
    sonuc["metadata_eksikligi_sinifa_bagli"] = bool(max(oranlar) >= 0.3 and (max(oranlar) - min(oranlar)) >= 0.3)
    return sonuc


def _yorum(genel: dict, cift_tablosu: pd.DataFrame) -> list[str]:
    k, t = genel["kenar"], genel["tum_goruntu"]
    satirlar = [
        f"Yalnızca görüntünün DÖRT KÖŞESİNİN (arka plan) genel parlaklık/renk sayılarıyla çalışan basit bir program "
        f"dengeli doğrulukta %{k['dengeli_dogruluk'] * 100:.1f} elde etti (şans düzeyi %{genel['sans_duzeyi'] * 100:.1f}). "
        f"Kısayol riski: {k['risk']}.",
        f"Tüm görüntünün sayılarıyla (yaprak dahil) %{t['dengeli_dogruluk'] * 100:.1f}: bu kısmen meşru olabilir "
        "(hastalıklı yaprak gerçekten daha sarı/kahverengidir), yalnızca bilgi içindir."]
    yuksek = cift_tablosu[cift_tablosu["risk"] == "yüksek"]
    if len(yuksek):
        ornek = ", ".join(f"{r.sinif_a}/{r.sinif_b} (%{r.dengeli_dogruluk * 100:.0f})" for r in yuksek.head(3).itertuples())
        satirlar.append(f"Yalnızca arka plan sayılarıyla %{YUKSEK_CIFT * 100:.0f} ve üzeri ayrışan sınıf çiftleri var: {ornek}. "
                        "Bu çiftlerde yüksek model doğruluğu hastalık/zararlı bilgisinden değil çekim koşulundan gelebilir.")
    if k["risk"] == "düşük" and not len(yuksek):
        satirlar.append("Arka plan sayılarıyla belirgin bir kısayol görünmüyor (bu, kısayol olmadığını KANITLAMAZ).")
    return satirlar


def _json_donustur(nesne):
    if isinstance(nesne, (np.integer,)):
        return int(nesne)
    if isinstance(nesne, (np.floating,)):
        return None if np.isnan(nesne) else float(nesne)
    if isinstance(nesne, (np.bool_,)):
        return bool(nesne)
    if isinstance(nesne, set):
        return sorted(nesne)
    raise TypeError(f"JSON'a çevrilemeyen tür: {type(nesne)}")


def rapor_yaz(sonuc: dict, klasor: Path, onek: str = "13") -> tuple[Path, Path]:
    """Sonucu JSON (özet) ve CSV (tüm sınıf çiftleri) olarak yazar. `sonuc` içinden _cift_tablosu ayrılır."""
    import json
    klasor.mkdir(parents=True, exist_ok=True)
    cift = sonuc.pop("_cift_tablosu", None)
    json_yolu = klasor / f"{onek}_kisayol_testi.json"
    json_yolu.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2, default=_json_donustur), encoding="utf-8")
    csv_yolu = klasor / f"{onek}_kisayol_cift_tablosu.csv"
    if cift is not None:
        cift.to_csv(csv_yolu, index=False, encoding="utf-8-sig")
    return json_yolu, csv_yolu


def ozeti_yazdir(sonuc: dict, yaz=print) -> None:
    g = sonuc["genel"]
    k, t = g["kenar"], g["tum_goruntu"]
    yaz(f"Kısayol testi: {g['ornek_sayisi']} görüntü, {g['sinif_sayisi']} sınıf | "
        f"ARKA PLAN sayılarıyla dengeli doğruluk %{k['dengeli_dogruluk'] * 100:.1f} (şans %{g['sans_duzeyi'] * 100:.1f}) "
        f"| RİSK: {k['risk'].upper()} | tüm görüntü sayılarıyla %{t['dengeli_dogruluk'] * 100:.1f} (kısmen meşru)")
    for satir in sonuc["yorum"]:
        yaz("  - " + satir)
    for u in sonuc.get("uyarilar", []):
        yaz("  UYARI: " + u)
    o = sonuc.get("oturum_analizi")
    if o and o.get("ayrik_donemli_ciftler"):
        yaz("  Çekim dönemi birbirinden AYRI sınıf çiftleri: " + "; ".join(
            f"{c['sinif_a']} {c['aylar_a']} / {c['sinif_b']} {c['aylar_b']}" for c in o["ayrik_donemli_ciftler"][:5]))
    if o and o.get("metadata_eksikligi_sinifa_bagli"):
        yaz("  UYARI: EXIF/metadata eksikliği sınıfa bağlı: " + ", ".join(
            f"{s} %{v * 100:.0f}" for s, v in o["metadata_eksik_oran_sinif_bazli"].items() if v >= 0.3))
