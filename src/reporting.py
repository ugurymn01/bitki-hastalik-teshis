"""Bitki bazlı rapor dosyaları (CSV / JSON / PNG).

Raporlar `report_directory/<model_sürümü>/` altına yazılır; böylece mevcut raporların
üzerine yazılmaz ve her eğitimin raporu ayrı saklanır.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import SinifBilgisi, Yapilandirma  # noqa: E402
from src.datasets import ETIKET_SUTUNU, DogrulamaSonucu  # noqa: E402


def rapor_klasoru(cfg: Yapilandirma, surum: str) -> Path:
    klasor = cfg.rapor_klasoru() / surum
    klasor.mkdir(parents=True, exist_ok=True)
    return klasor


def csv_yaz(tablo: pd.DataFrame, yol: Path, index: bool = False) -> Path:
    tablo.to_csv(yol, index=index, encoding="utf-8-sig")
    return yol


def json_yaz(veri: dict, yol: Path) -> Path:
    yol.write_text(json.dumps(veri, ensure_ascii=False, indent=4, default=_json_donustur),
                   encoding="utf-8")
    return yol


def _json_donustur(nesne):
    if isinstance(nesne, (np.integer,)):
        return int(nesne)
    if isinstance(nesne, (np.floating,)):
        return None if np.isnan(nesne) else float(nesne)
    if isinstance(nesne, Path):
        return str(nesne)
    raise TypeError(f"JSON'a çevrilemeyen tür: {type(nesne)}")


def sinif_agirliklari_hesapla(etiketler: pd.Series, sinif_sayisi: int) -> np.ndarray:
    """n_örnek / (sınıf_sayısı * sınıf_örnek_sayısı) — mevcut notebooklardaki formül."""
    sayilar = etiketler.value_counts().reindex(range(sinif_sayisi)).fillna(0).to_numpy(dtype=float)
    if (sayilar == 0).any():
        raise ValueError("Eğitim bölümünde örneği olmayan sınıf var; ağırlık hesaplanamaz.")
    return len(etiketler) / (sinif_sayisi * sayilar)


def veri_raporlarini_yaz(klasor: Path, cfg: Yapilandirma, tablo: pd.DataFrame, siniflar: SinifBilgisi,
                         dogrulama: DogrulamaSonucu, agirliklar: np.ndarray) -> dict:
    """Veri tarafı raporları: dağılım, özet, ağırlıklar, bölme bilgisi, bölüm özeti, sızıntı."""
    yollar = {}
    bolum_sutunu = cfg.split_column
    sinif_ad = dict(enumerate(siniflar.sinif_adlari))
    turkce_ad = dict(enumerate(siniflar.turkce_adlar))

    # 1) sınıf dağılımı
    if ETIKET_SUTUNU in tablo.columns:
        sayilar = tablo[ETIKET_SUTUNU].value_counts().reindex(range(siniflar.sayi)).fillna(0).astype(int)
        dagilim = pd.DataFrame({
            "sinif_indeksi": range(siniflar.sayi),
            "sinif": [sinif_ad[i] for i in range(siniflar.sayi)],
            "turkce_sinif": [turkce_ad[i] for i in range(siniflar.sayi)],
            "goruntu_sayisi": sayilar.values,
        })
        yollar["sinif_dagilimi"] = csv_yaz(dagilim, klasor / "01_sinif_dagilimi.csv")

        # 5) bölüm özeti
        capraz = pd.crosstab(tablo[ETIKET_SUTUNU], tablo[bolum_sutunu]).reindex(range(siniflar.sayi), fill_value=0)
        ozet = capraz.copy()
        ozet["toplam"] = ozet.sum(axis=1)
        ozet.insert(0, "turkce_sinif", [turkce_ad[i] for i in ozet.index])
        ozet.index.name = "sinif_indeksi"
        yollar["bolumler_ozeti"] = csv_yaz(ozet.reset_index(), klasor / "02_veri_bolumleri_ozeti.csv")

        # 3) sınıf ağırlıkları (kullanılsın veya kullanılmasın raporlanır)
        agirlik_tablosu = pd.DataFrame({
            "sinif_indeksi": range(siniflar.sayi),
            "sinif": [sinif_ad[i] for i in range(siniflar.sayi)],
            "turkce_sinif": [turkce_ad[i] for i in range(siniflar.sayi)],
            "egitim_goruntu_sayisi": [int(((tablo[bolum_sutunu] == cfg.train_split_name)
                                           & (tablo[ETIKET_SUTUNU] == i)).sum()) for i in range(siniflar.sayi)],
            "sinif_agirligi": agirliklar,
            "egitimde_kullanildi": cfg.use_class_weights,
        })
        yollar["sinif_agirliklari"] = csv_yaz(agirlik_tablosu, klasor / "02_sinif_agirliklari.csv")

    # 2) veri analizi özeti
    bolum_sayilari = {str(k): int(v) for k, v in tablo[bolum_sutunu].value_counts().items()}
    yollar["veri_analizi_ozeti"] = json_yaz({
        "bitki": cfg.display_name,
        "plant_id": cfg.plant_id,
        "toplam_goruntu": int(len(tablo)),
        "toplam_sinif": siniflar.sayi,
        "toplam_benzerlik_grubu": int(tablo[cfg.group_column].nunique()),
        "birden_fazla_goruntulu_grup": int((tablo.groupby(cfg.group_column).size() > 1).sum()),
        "en_buyuk_grup": int(tablo.groupby(cfg.group_column).size().max()),
        "bolum_sayilari": bolum_sayilari,
        "goruntu_boyutu": cfg.image_size,
        "on_isleme": cfg.preprocessing,
        "artirma": cfg.augmentation,
        "uyarilar": dogrulama.uyarilar,
        "yakin_komsu_kontrolu": dogrulama.yakin_ozet,
        "olusturma": datetime.now().isoformat(timespec="seconds"),
    }, klasor / "01_veri_analizi_ozeti.json")

    # 4) veri bölme bilgileri
    yollar["veri_bolme_bilgileri"] = json_yaz({
        "tohum": cfg.random_seed,
        "toplam_goruntu": int(len(tablo)),
        **{k: bolum_sayilari.get(k, 0) for k in (cfg.train_split_name, cfg.validation_split_name,
                                                 cfg.test_split_name)},
        "bolunmus_benzerlik_grubu": int(len(dogrulama.sizinti_ayrinti)),
        "not": "Bölme bu altyapı tarafından yapılmadı; mevcut bölme dosyası olduğu gibi kullanıldı.",
    }, klasor / "02_veri_bolme_bilgileri.json")

    # 6) veri sızıntısı kontrolü
    sizinti = dogrulama.sizinti_ozeti.copy()
    yollar["veri_sizintisi"] = csv_yaz(sizinti, klasor / "02_veri_sizintisi_kontrolu.csv")
    if dogrulama.yakin_ozet:
        yollar["yakin_komsu"] = csv_yaz(dogrulama.yakin_ciftler, klasor / "02_yakin_komsu_kontrolu.csv")
    if len(dogrulama.sizinti_ayrinti):
        yollar["veri_sizintisi_ayrinti"] = csv_yaz(
            dogrulama.sizinti_ayrinti, klasor / "02_veri_sizintisi_gruplar.csv")
    return yollar


def egitim_gecmisi_yaz(klasor: Path, gecmis: list[dict]) -> Path:
    return csv_yaz(pd.DataFrame(gecmis), klasor / "03_egitim_gecmisi.csv")


def esik_tablosu_yaz(klasor: Path, tablo: pd.DataFrame, secilen: float, neden: str) -> Path:
    cikti = tablo.copy()
    cikti["secilen_esik"] = np.isclose(cikti["guven_esigi"], secilen)
    cikti["secim_nedeni"] = np.where(cikti["secilen_esik"], neden, "")
    return csv_yaz(cikti, klasor / "03_dogrulama_guven_esigi_tablosu.csv")


def test_sonuclari_yaz(klasor: Path, tahmin_df: pd.DataFrame) -> Path:
    return csv_yaz(tahmin_df, klasor / "04_model_test_sonuclari.csv")


def performans_ozeti_yaz(klasor: Path, ozet: dict) -> Path:
    return json_yaz(ozet, klasor / "04_model_performans_ozeti.json")


def karisiklik_matrisi_yaz(klasor: Path, matris: pd.DataFrame, baslik: str) -> tuple[Path, Path]:
    csv_yolu = csv_yaz(matris, klasor / "04_karisiklik_matrisi.csv", index=True)
    n = len(matris)
    fig, eksen = plt.subplots(figsize=(max(6, n * 0.9), max(5, n * 0.8)))
    goruntu = eksen.imshow(matris.values, cmap="Blues")
    eksen.set_xticks(range(n))
    eksen.set_yticks(range(n))
    eksen.set_xticklabels(matris.columns, rotation=45, ha="right", fontsize=8)
    eksen.set_yticklabels(matris.index, fontsize=8)
    eksen.set_xlabel("Tahmin")
    eksen.set_ylabel("Gerçek")
    eksen.set_title(baslik)
    esik = matris.values.max() / 2 if matris.values.size else 0
    for i in range(n):
        for j in range(n):
            deger = int(matris.values[i, j])
            eksen.text(j, i, deger, ha="center", va="center", fontsize=8,
                       color="white" if deger > esik else "black")
    fig.colorbar(goruntu, ax=eksen)
    fig.tight_layout()
    png_yolu = klasor / "04_karisiklik_matrisi.png"
    fig.savefig(png_yolu, dpi=150)
    plt.close(fig)
    return csv_yolu, png_yolu


def yuksek_guvenli_yanlislar_yaz(klasor: Path, tablo: pd.DataFrame) -> Path:
    return csv_yaz(tablo, klasor / "04_yuksek_guvenli_yanlis_tahminler.csv")


def sinif_bazli_yaz(klasor: Path, tablo: pd.DataFrame, onek: str = "04") -> Path:
    return csv_yaz(tablo, klasor / f"{onek}_sinif_bazli_sonuclar.csv")


def kategori_bazli_yaz(klasor: Path, tablo: pd.DataFrame, onek: str = "04") -> Path:
    return csv_yaz(tablo, klasor / f"{onek}_kategori_bazli_sonuclar.csv")


def siniflandirma_raporu_yaz(klasor: Path, metin: str) -> Path:
    yol = klasor / "04_siniflandirma_raporu.txt"
    yol.write_text(metin, encoding="utf-8")
    return yol
