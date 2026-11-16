"""Çıkarım döngüsü, güven eşiği analizi ve test metrikleri."""
from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import KATEGORILER, SinifBilgisi, Yapilandirma
from src.datasets import ETIKET_SUTUNU
from src.hatalar import EgitimHatasi, VeriGuvenligiHatasi, cuda_korumasi
from src.models import cikti_boyutunu_kontrol_et

KUCUK_KUME_SINIRI = 300  # bundan küçük doğrulama kümesinde eşik seçimi gürültülü sayılır


def wilson_araligi(basari: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Oran için %95 Wilson güven aralığı (küçük örneklemde normal yaklaşımdan güvenilirdir)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = basari / n
    payda = 1 + z * z / n
    merkez = (p + z * z / (2 * n)) / payda
    yari = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return float(max(0.0, merkez - yari)), float(min(1.0, merkez + yari))


def esik_guvenilirlik_notu(dogrulama_sayisi: int) -> str | None:
    if dogrulama_sayisi < KUCUK_KUME_SINIRI:
        return (f"Doğrulama kümesi küçük (N={dogrulama_sayisi} < {KUCUK_KUME_SINIRI}); güven eşiği tek bir "
                "küçük kümeden seçildiği için gürültülüdür, sonuçları kesin kabul etmeyin.")
    return None


ESIK_ADAYLARI = [round(x, 2) for x in np.arange(0.50, 0.951, 0.05)]
OTOMATIK = "Otomatik sonuç"
INCELEME = "İncelemeye yönlendirildi"


class CikarimSonucu(NamedTuple):
    kayip: float
    dogruluk: float
    gercekler: np.ndarray
    tahminler: np.ndarray
    olasiliklar: np.ndarray


def etiketleri_kontrol_et(etiketler: torch.Tensor, sinif_sayisi: int) -> None:
    """Etiketler CUDA'ya gönderilmeden önce 0..sinif_sayisi-1 aralığında doğrulanır."""
    en_kucuk, en_buyuk = int(etiketler.min()), int(etiketler.max())
    if en_kucuk < 0 or en_buyuk >= sinif_sayisi:
        raise VeriGuvenligiHatasi(
            f"Etiket aralığı hatalı: {en_kucuk}-{en_buyuk}; beklenen: 0-{sinif_sayisi - 1}")


@torch.inference_mode()
def modeli_degerlendir(model, loader, kayip_fonksiyonu, cihaz, sinif_sayisi: int,
                       karma_hassasiyet: bool = False) -> CikarimSonucu:
    model.eval()
    toplam_kayip, toplam_dogru, toplam_ornek = 0.0, 0, 0
    gercekler, tahminler, olasiliklar = [], [], []

    with cuda_korumasi("Değerlendirme"):
        for goruntuler, etiketler in loader:
            etiketleri_kontrol_et(etiketler, sinif_sayisi)
            goruntuler = goruntuler.to(cihaz, non_blocking=True)
            etiketler = etiketler.to(cihaz, non_blocking=True)

            with torch.amp.autocast(device_type=cihaz.type,
                                    enabled=karma_hassasiyet and cihaz.type == "cuda"):
                ciktilar = model(goruntuler)
                cikti_boyutunu_kontrol_et(ciktilar, sinif_sayisi, goruntuler.size(0))
                kayip = kayip_fonksiyonu(ciktilar.float(), etiketler) if kayip_fonksiyonu else None
            olasilik = torch.softmax(ciktilar.float(), dim=1)
            tahmin = olasilik.argmax(dim=1)

            n = goruntuler.size(0)
            if kayip is not None:
                toplam_kayip += float(kayip.detach().cpu()) * n
            toplam_dogru += int((tahmin == etiketler).sum().detach().cpu())
            toplam_ornek += n
            gercekler.extend(etiketler.detach().cpu().tolist())
            tahminler.extend(tahmin.detach().cpu().tolist())
            olasiliklar.extend(olasilik.detach().cpu().numpy())

    if toplam_ornek == 0:
        raise EgitimHatasi("Değerlendirilecek görüntü yok (boş veri bölümü).")
    return CikarimSonucu(toplam_kayip / toplam_ornek, toplam_dogru / toplam_ornek,
                         np.asarray(gercekler), np.asarray(tahminler), np.asarray(olasiliklar))


def sutun_adi(sinif_adi: str) -> str:
    return "olasilik_" + re.sub(r"[^0-9a-z]+", "_", sinif_adi.lower()).strip("_")


def tahmin_tablosu_olustur(tablo: pd.DataFrame, olasiliklar: np.ndarray, gercekler: np.ndarray,
                           siniflar: SinifBilgisi, esik: float,
                           inceleme_sinif_indeksleri: list | None = None) -> pd.DataFrame:
    """Her görüntü için tahmin, ikinci tahmin, güven ve karar bilgisi (eski rapor biçimiyle uyumlu).

    inceleme_sinif_indeksleri: bu sınıflardan biri tahmin edilirse güven ne olursa olsun karar
    "incelemeye yönlendirildi" olur (az örnekli / güvenilmez sınıflar).
    """
    if len(tablo) != len(olasiliklar):
        raise EgitimHatasi("Tablo satır sayısı ile tahmin sayısı uyuşmuyor.")
    sirali = np.argsort(-olasiliklar, axis=1)
    birinci, ikinci = sirali[:, 0], sirali[:, 1]
    satir = np.arange(len(olasiliklar))
    guven, ikinci_guven = olasiliklar[satir, birinci], olasiliklar[satir, ikinci]
    turkce = np.asarray(siniflar.turkce_adlar, dtype=object)

    sonuc = tablo.drop(columns=[ETIKET_SUTUNU], errors="ignore").reset_index(drop=True).copy()
    sonuc["gercek_sinif_indeksi"] = gercekler
    sonuc["tahmin_sinif_indeksi"] = birinci
    sonuc["ikinci_tahmin_indeksi"] = ikinci
    sonuc["gercek_sinif"] = turkce[gercekler]
    sonuc["tahmin_edilen_sinif"] = turkce[birinci]
    sonuc["ikinci_tahmin"] = turkce[ikinci]
    sonuc["guven"] = guven
    sonuc["ikinci_guven"] = ikinci_guven
    sonuc["guven_farki"] = guven - ikinci_guven
    sonuc["dogru_tahmin"] = birinci == gercekler
    deneysel = np.isin(birinci, list(inceleme_sinif_indeksleri or []))
    sonuc["deneysel_sinif_tahmini"] = deneysel
    sonuc["sonuc_turu"] = np.where((guven >= esik) & ~deneysel, OTOMATIK, INCELEME)
    for i, ad in enumerate(siniflar.sinif_adlari):
        sonuc[sutun_adi(ad)] = olasiliklar[:, i]
    return sonuc


def esik_tablosu(tahmin_df: pd.DataFrame, esikler=ESIK_ADAYLARI) -> pd.DataFrame:
    dogru = tahmin_df["dogru_tahmin"].to_numpy()
    guven = tahmin_df["guven"].to_numpy()
    satirlar = []
    for esik in esikler:
        otomatik = guven >= esik
        n_oto = int(otomatik.sum())
        alt, ust = wilson_araligi(int(dogru[otomatik].sum()), n_oto)
        satirlar.append({
            "guven_esigi": float(esik),
            "otomatik_sonuc_sayisi": n_oto,
            "otomatik_sonuc_orani": n_oto / len(dogru),
            "otomatik_sonuc_dogrulugu": float(dogru[otomatik].mean()) if n_oto else float("nan"),
            "otomatik_dogruluk_alt_sinir95": alt,
            "incelemeye_giden": int((~otomatik).sum()),
            "otomatikten_gecen_yanlis": int((~dogru & otomatik).sum()),
            "yakalanan_yanlis_tahmin": int((~dogru & ~otomatik).sum()),
            "incelemeye_giden_dogru_tahmin": int((dogru & ~otomatik).sum()),
        })
    return pd.DataFrame(satirlar)


def esik_sec(tablo: pd.DataFrame, cfg: Yapilandirma) -> tuple[float, str]:
    """Güven eşiğini YALNIZCA doğrulama tablosundan seçer.

    mode=validation: hedef otomatik-sonuç doğruluğunu ve en düşük otomatik oranı sağlayan
    en küçük eşik. Hiçbiri sağlamazsa YAML'daki confidence_threshold kullanılır.
    mode=fixed: YAML'daki confidence_threshold kullanılır.
    """
    if cfg.confidence_threshold_mode == "fixed":
        return float(cfg.confidence_threshold), "yaml_sabit_deger"
    uygun = tablo[(tablo["otomatik_sonuc_dogrulugu"] >= cfg.threshold_target_accuracy)
                  & (tablo["otomatik_sonuc_orani"] >= cfg.threshold_min_auto_rate)]
    if len(uygun):
        return float(uygun["guven_esigi"].min()), "dogrulama_kumesinden_secildi"
    return float(cfg.confidence_threshold), "dogrulamada_uygun_esik_yok_yaml_degeri"


def grup_bazli_dogruluk(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi,
                        grup_sutunu: str = "benzerlik_grubu") -> tuple[float, int]:
    """Aynı gruptaki olasılıkları ortalar; grup başına tek tahminle doğruluk hesaplar."""
    if grup_sutunu not in tahmin_df.columns:
        raise VeriGuvenligiHatasi(f"Grup sütunu yok: {grup_sutunu}")
    olasilik_sutunlari = [sutun_adi(ad) for ad in siniflar.sinif_adlari]
    etiket_sayisi = tahmin_df.groupby(grup_sutunu)["gercek_sinif_indeksi"].nunique()
    if (etiket_sayisi > 1).any():
        raise VeriGuvenligiHatasi(
            f"{int((etiket_sayisi > 1).sum())} test grubunda farklı etiketler var; "
            "grup bazlı doğruluk güvenilir hesaplanamaz.")
    grup_olasilik = tahmin_df.groupby(grup_sutunu)[olasilik_sutunlari].mean()
    grup_gercek = tahmin_df.groupby(grup_sutunu)["gercek_sinif_indeksi"].first()
    grup_tahmin = np.argmax(grup_olasilik.values, axis=1)
    return float(accuracy_score(grup_gercek.values, grup_tahmin)), int(len(grup_gercek))


def ozet_metrikleri(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi, esik: float) -> dict:
    gercek = tahmin_df["gercek_sinif_indeksi"].to_numpy()
    tahmin = tahmin_df["tahmin_sinif_indeksi"].to_numpy()
    oto = tahmin_df["sonuc_turu"] == OTOMATIK
    dogru = tahmin_df["dogru_tahmin"]
    alt, ust = wilson_araligi(int(dogru.sum()), len(dogru))
    oto_alt, oto_ust = wilson_araligi(int(dogru[oto].sum()), int(oto.sum()))
    return {
        "test_goruntu_sayisi": int(len(tahmin_df)),
        "test_dogrulugu_guven_araligi95": [alt, ust],
        "otomatik_sonuc_dogrulugu_guven_araligi95": [oto_alt, oto_ust],
        "test_dogrulugu": float(accuracy_score(gercek, tahmin)),
        "weighted_f1": float(f1_score(gercek, tahmin, average="weighted", zero_division=0)),
        "guven_esigi": float(esik),
        "deneysel_sinif_tahmini_sayisi": int(tahmin_df["deneysel_sinif_tahmini"].sum())
        if "deneysel_sinif_tahmini" in tahmin_df else 0,
        "otomatik_sonuc_sayisi": int(oto.sum()),
        "otomatik_sonuc_orani": float(oto.mean()),
        "otomatik_sonuc_dogrulugu": float(dogru[oto].mean()) if oto.any() else None,
        "incelemeye_giden": int((~oto).sum()),
        "otomatikten_gecen_yanlis": int((~dogru & oto).sum()),
        "yuksek_guvenli_yanlis_sayisi": int(len(yuksek_guvenli_yanlislar(tahmin_df, esik))),
    }


def siniflandirma_raporu(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi) -> str:
    return classification_report(
        tahmin_df["gercek_sinif_indeksi"], tahmin_df["tahmin_sinif_indeksi"],
        labels=list(range(siniflar.sayi)), target_names=siniflar.turkce_adlar,
        digits=4, zero_division=0)


def sinif_bazli_sonuclar(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi) -> pd.DataFrame:
    """Sınıf başına destek sayısı, duyarlılık (recall) ve %95 Wilson aralığı. Küçük destekleri görünür kılar."""
    satirlar = []
    gercek = tahmin_df["gercek_sinif_indeksi"].to_numpy()
    tahmin = tahmin_df["tahmin_sinif_indeksi"].to_numpy()
    for i in range(siniflar.sayi):
        destek = int((gercek == i).sum())
        dogru = int(((gercek == i) & (tahmin == i)).sum())
        tahmin_edilen = int((tahmin == i).sum())
        alt, ust = wilson_araligi(dogru, destek)
        satirlar.append({
            "sinif_indeksi": i, "turkce_sinif": siniflar.turkce_adlar[i], "destek": destek, "dogru": dogru,
            "duyarlilik_recall": dogru / destek if destek else float("nan"),
            "recall_alt_sinir95": alt, "recall_ust_sinir95": ust,
            "kesinlik_precision": dogru / tahmin_edilen if tahmin_edilen else float("nan"),
            "uyari": "destek < 20: bu sınıfın sonucu istatistiksel olarak zayıf" if 0 < destek < 20 else "",
        })
    return pd.DataFrame(satirlar)


def kategori_bazli_sonuclar(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi) -> pd.DataFrame:
    """Sorun türü (kategori) başına sonuç.

    tam_sinif_dogruluk: model tam sınıfı doğru buldu mu.
    tur_dogruluk: model en azından sorunun TÜRÜNÜ doğru buldu mu (örn. azot yerine potasyum dese de ikisi
    'besin eksikliği' olduğu için tür doğrudur).
    """
    if not siniflar.kategoriler:
        raise ValueError("Bu model için sınıf kategorileri tanımlı değil.")
    kat = siniflar.kategoriler
    gercek = tahmin_df["gercek_sinif_indeksi"].to_numpy()
    tahmin = tahmin_df["tahmin_sinif_indeksi"].to_numpy()
    kat_gercek = np.array([kat[i] for i in gercek])
    kat_tahmin = np.array([kat[i] for i in tahmin])
    satirlar = []
    for kimlik, ad in KATEGORILER.items():
        m = kat_gercek == kimlik
        destek = int(m.sum())
        if destek == 0:
            continue
        tam = int((gercek[m] == tahmin[m]).sum())
        tur = int((kat_tahmin[m] == kimlik).sum())
        t_alt, t_ust = wilson_araligi(tam, destek)
        k_alt, k_ust = wilson_araligi(tur, destek)
        satirlar.append({
            "kategori": kimlik, "kategori_adi": ad, "sinif_sayisi": int(sum(1 for k in kat if k == kimlik)),
            "destek": destek, "tam_sinif_dogru": tam, "tam_sinif_dogruluk": tam / destek,
            "tam_sinif_alt_sinir95": t_alt, "tam_sinif_ust_sinir95": t_ust,
            "tur_dogru": tur, "tur_dogruluk": tur / destek,
            "tur_alt_sinir95": k_alt, "tur_ust_sinir95": k_ust,
            "uyari": "destek < 20: sonuç zayıf" if destek < 20 else ""})
    return pd.DataFrame(satirlar)


def karisiklik_matrisi(tahmin_df: pd.DataFrame, siniflar: SinifBilgisi) -> pd.DataFrame:
    matris = confusion_matrix(tahmin_df["gercek_sinif_indeksi"], tahmin_df["tahmin_sinif_indeksi"],
                              labels=list(range(siniflar.sayi)))
    return pd.DataFrame(matris, index=siniflar.turkce_adlar, columns=siniflar.turkce_adlar)


def yuksek_guvenli_yanlislar(tahmin_df: pd.DataFrame, esik: float) -> pd.DataFrame:
    """Güven eşiğini geçtiği halde yanlış olan tahminler (otomatik sonuçtan geçen hatalar)."""
    secim = (~tahmin_df["dogru_tahmin"]) & (tahmin_df["guven"] >= esik)
    return tahmin_df[secim].sort_values("guven", ascending=False).reset_index(drop=True)
