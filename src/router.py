"""Bitki türü yönlendiricisi (router) için güvenli altyapı.

Hedef sınıflar: asma, kahve, diger_bilinmiyor. Güvenilir 'diger_bilinmiyor' verisi hazır
olana kadar router KULLANILAMAZ ve eğitilemez; bu durumda kullanıcıdan --plant istenir.

Kurallar: sahte veri üretilmez, internetten veri indirilmez, mevcut hastalık etiketleri
'bilinmiyor' sınıfına dönüştürülmez.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import registry
from src.config import PROJE_KOKU, Yapilandirma, yukle
from src.hatalar import KayitDefteriHatasi, RouterHazirDegilHatasi

ROUTER_PLANT_ID = "bitki_turu"
ROUTER_CONFIG = PROJE_KOKU / "configs" / "bitki_turu.yaml"
BILINMIYOR = "diger_bilinmiyor"
VARSAYILAN_SINIFLAR = ("asma", "kahve", BILINMIYOR)
ROUTER_VERI_KLASORU = PROJE_KOKU / "veri" / "router"
MANIFEST_SUTUNLARI = ("dosya_yolu", "bitki_sinifi", "benzerlik_grubu", "kaynak",
                      "lisans_veya_izin_notu", "bolum")
GERI_DONUS_MESAJI = ("Bitki türü yönlendiricisi henüz hazır değil. Şimdilik bitkiyi siz belirtin: "
                     "python src/predict.py --plant <asma|kahve> --image <dosya>")


@dataclass
class BitkiKarari:
    plant_id: str | None
    guven: float
    ikinci_plant_id: str | None
    karar: str  # "uzman_modele_yonlendir" | "bilinmiyor"


def hazirlik_klasorlerini_olustur(sinif_adlari=VARSAYILAN_SINIFLAR, kok: Path = ROUTER_VERI_KLASORU) -> Path:
    """Boş klasörleri ve manifest şablonunu oluşturur. Var olan dosyaların üzerine yazmaz."""
    for ad in sinif_adlari:
        (kok / ad).mkdir(parents=True, exist_ok=True)
    sablon = kok / "router_manifest_sablonu.csv"
    if not sablon.exists():
        sablon.write_text(",".join(MANIFEST_SUTUNLARI) + "\n", encoding="utf-8-sig")
    return kok


def _router_ayari(cfg: Yapilandirma) -> dict:
    ayar = dict(cfg.router or {})
    ayar.setdefault("min_images_per_class", 100)
    ayar.setdefault("unknown_class_name", BILINMIYOR)
    ayar.setdefault("router_confidence_threshold", 0.90)
    return ayar


def veri_durumu(cfg: Yapilandirma) -> dict:
    """Router verisinin hazır olup olmadığını denetler; eksikleri liste olarak döndürür."""
    ayar = _router_ayari(cfg)
    siniflar = list(cfg.classes or VARSAYILAN_SINIFLAR)
    manifest = cfg.mutlak(cfg.split_csv)
    eksikler: list[str] = []
    sayilar: dict = {}

    if not manifest.exists():
        eksikler.append(
            f"Manifest dosyası yok: {manifest}. Şablon: veri/router/router_manifest_sablonu.csv "
            "(doldurup router_manifest.csv olarak kaydedin).")
        return {"hazir": False, "eksikler": eksikler, "sayilar": sayilar}

    tablo = pd.read_csv(manifest, encoding="utf-8-sig")
    eksik_sutun = [s for s in MANIFEST_SUTUNLARI if s not in tablo.columns]
    if eksik_sutun:
        eksikler.append(f"Manifestte eksik sütunlar: {eksik_sutun}")
        return {"hazir": False, "eksikler": eksikler, "sayilar": sayilar}

    sayilar = {s: int((tablo[cfg.label_column] == s).sum()) for s in siniflar}
    for sinif, adet in sayilar.items():
        if adet < ayar["min_images_per_class"]:
            eksikler.append(f"'{sinif}' için {adet} görüntü var; en az {ayar['min_images_per_class']} gerekli.")
    bilinmiyor = tablo[tablo[cfg.label_column] == ayar["unknown_class_name"]]
    if len(bilinmiyor):
        kaynaksiz = bilinmiyor["kaynak"].isna() | (bilinmiyor["kaynak"].astype(str).str.strip() == "")
        izinsiz = bilinmiyor["lisans_veya_izin_notu"].isna() | \
            (bilinmiyor["lisans_veya_izin_notu"].astype(str).str.strip() == "")
        if kaynaksiz.any() or izinsiz.any():
            eksikler.append(f"'{ayar['unknown_class_name']}' satırlarında kaynak veya lisans/izin notu boş "
                            f"({int((kaynaksiz | izinsiz).sum())} satır). Güvenilirlik için zorunlu.")
    yok = [str(y) for y in tablo[cfg.raw_image_column].astype(str) if not Path(y).exists()]
    if yok:
        eksikler.append(f"{len(yok)} manifest görüntüsü bulunamadı. Örnek: {yok[0]}")
    return {"hazir": not eksikler, "eksikler": eksikler, "sayilar": sayilar}


def veri_hazir_mi_kontrol_et(cfg: Yapilandirma) -> None:
    durum = veri_durumu(cfg)
    if not durum["hazir"]:
        raise RouterHazirDegilHatasi(
            "Router eğitimi başlatılmadı; 'diger_bilinmiyor' verisi hazır değil:\n  - "
            + "\n  - ".join(durum["eksikler"])
            + "\nSahte veri üretmeyin, mevcut hastalık etiketlerini 'bilinmiyor'a dönüştürmeyin. "
              "Ayrıntı: veri/router/README_ROUTER_VERISI.md")


def router_modeli_hazir_mi(registry_yolu=None) -> bool:
    try:
        registry.kayit_bul(ROUTER_PLANT_ID, yol=registry_yolu)
        return True
    except KayitDefteriHatasi:
        return False


def bitkiyi_belirle(goruntu_yolu: str | Path, registry_yolu=None, cihaz_tercihi: str = "auto") -> BitkiKarari:
    """Fotoğraftan bitki türünü belirler. Router hazır değilse açık bir hata verir."""
    if not router_modeli_hazir_mi(registry_yolu):
        raise RouterHazirDegilHatasi(GERI_DONUS_MESAJI)
    from src import predict  # yalnızca router hazırsa yüklenir
    sonuc = predict.tahmin_et(ROUTER_PLANT_ID, goruntu_yolu, registry_yolu=registry_yolu,
                              cihaz_tercihi=cihaz_tercihi)
    cfg = yukle(ROUTER_CONFIG)
    esik = _router_ayari(cfg)["router_confidence_threshold"]
    secilen = sonuc["tahmin_sinif_adi"]
    if secilen == BILINMIYOR or sonuc["guven"] < esik:
        return BitkiKarari(None, sonuc["guven"], sonuc["ikinci_tahmin_sinif_adi"], "bilinmiyor")
    return BitkiKarari(secilen, sonuc["guven"], sonuc["ikinci_tahmin_sinif_adi"], "uzman_modele_yonlendir")


def otomatik_tahmin(goruntu_yolu: str | Path, registry_yolu=None, cihaz_tercihi: str = "auto") -> dict:
    """Router bitkiyi belirler; yalnızca İLGİLİ uzman modeli registry üzerinden yükler."""
    from src import predict
    karar = bitkiyi_belirle(goruntu_yolu, registry_yolu, cihaz_tercihi)
    if karar.plant_id is None:
        raise RouterHazirDegilHatasi(
            f"Bitki türü güvenle belirlenemedi (güven %{karar.guven * 100:.1f}). "
            "Lütfen --plant ile bitkiyi belirtin.")
    return predict.tahmin_et(karar.plant_id, goruntu_yolu, registry_yolu=registry_yolu,
                             cihaz_tercihi=cihaz_tercihi)
