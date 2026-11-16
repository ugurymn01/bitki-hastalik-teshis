"""Tek görüntü tahmini. Model registry üzerinden yalnızca gerekli uzman modeli yükler.

Kullanım:
    python src/predict.py --plant kahve --image "fotoğraf.jpg"
    python src/predict.py --plant asma  --image "fotoğraf.jpg"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, UnidentifiedImageError

from src import registry
from src.config import KATEGORILER, Yapilandirma, yapilandirma_olustur, yukle
from src.evaluation import INCELEME, OTOMATIK
from src.hatalar import EgitimHatasi, ProjeHatasi, konsolu_utf8_yap
from src.models import checkpoint_oku, checkpoint_yukle, model_olustur
from src.preprocessing import degerlendirme_donusumu, hazirlama_donusumu


def _model_ayari(kayit: dict, checkpoint: dict) -> Yapilandirma:
    """Ön işleme, modelin eğitildiği ayarlara göre yapılır (checkpoint'te yoksa kayıtlı YAML'a göre)."""
    if checkpoint.get("yapilandirma"):
        return yapilandirma_olustur(checkpoint["yapilandirma"], zorunlu_kontrol=False)
    yaml_yolu = kayit.get("config_path")
    if not yaml_yolu:
        raise EgitimHatasi(f"{kayit['plant_id']} kaydında config_path yok; ön işleme ayarı bulunamadı.")
    return yukle(registry.mutlak_yol(yaml_yolu))


def tahmin_et(plant_id: str, goruntu_yolu: str | Path, surum: str | None = None, registry_yolu=None,
              cihaz_tercihi: str = "auto") -> dict:
    goruntu_yolu = Path(goruntu_yolu)
    if not goruntu_yolu.exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {goruntu_yolu}")

    kayit = registry.kayit_bul(plant_id, surum, registry_yolu)
    model_yolu = registry.mutlak_yol(kayit["model_path"])
    cihaz = torch.device("cuda" if cihaz_tercihi != "cpu" and torch.cuda.is_available() else "cpu")

    checkpoint = checkpoint_oku(model_yolu)
    cfg = _model_ayari(kayit, checkpoint)
    sinif_sayisi = int(kayit["class_count"])

    try:
        hazir = _goruntuyu_hazirla(goruntu_yolu, cfg)
    except UnidentifiedImageError as hata:
        raise EgitimHatasi(f"Görüntü dosyası okunamadı (bozuk veya desteklenmeyen biçim): {goruntu_yolu}") from hata
    girdi = degerlendirme_donusumu(cfg)(hazir).unsqueeze(0)

    # Yalnızca bu uzman model oluşturulur ve cihaza yüklenir.
    model = model_olustur(kayit["architecture"], sinif_sayisi, False, cfg.dropout)
    checkpoint_yukle(model_yolu, model, sinif_sayisi)
    model = model.to(cihaz).eval()
    try:
        with torch.inference_mode():
            olasiliklar = torch.softmax(model(girdi.to(cihaz)), dim=1)[0].cpu()
    finally:
        del model
        if cihaz.type == "cuda":
            torch.cuda.empty_cache()

    if olasiliklar.numel() != sinif_sayisi:
        raise EgitimHatasi(f"Model çıktı boyutu {olasiliklar.numel()}; registry class_count={sinif_sayisi}.")
    sirali = torch.argsort(olasiliklar, descending=True).tolist()
    ilk, ikinci = sirali[0], sirali[1]
    guven, ikinci_guven = float(olasiliklar[ilk]), float(olasiliklar[ikinci])
    esik = float(kayit["confidence_threshold"])
    deneysel_listesi = kayit.get("low_reliability_classes") or []
    deneysel_tahmin = kayit["class_names"][ilk] in deneysel_listesi
    otomatik = guven >= esik and not deneysel_tahmin  # az örnekli sınıflar HİÇBİR ZAMAN otomatik karar olmaz
    kategoriler = kayit.get("class_categories")
    kategori = kategoriler[ilk] if kategoriler else None
    return {
        "plant_id": plant_id,
        "model_version": kayit["model_version"],
        "goruntu": str(goruntu_yolu),
        "tahmin": kayit["turkish_class_names"][ilk],
        "tahmin_sinif_adi": kayit["class_names"][ilk],
        "tahmin_indeksi": ilk,
        "guven": guven,
        "ikinci_tahmin": kayit["turkish_class_names"][ikinci],
        "ikinci_tahmin_sinif_adi": kayit["class_names"][ikinci],
        "ikinci_guven": ikinci_guven,
        "guven_farki": guven - ikinci_guven,
        "guven_esigi": esik,
        "otomatik": otomatik,
        "karar": OTOMATIK if otomatik else INCELEME,
        "deneysel_sinif": deneysel_tahmin,
        "kategori": kategori,
        "kategori_adi": KATEGORILER.get(kategori) if kategori else None,
        "uyari": ("Bu sınıfın tahmini DENEYSEL (eğitimde az örnek var); sonucu kesin kabul etmeyin, "
                  "bir uzmana doğrulatın.") if deneysel_tahmin else None,
        "olasiliklar": {kayit["turkish_class_names"][i]: float(olasiliklar[i]) for i in sirali},
    }


def _goruntuyu_hazirla(yol: Path, cfg: Yapilandirma) -> Image.Image:
    with Image.open(yol) as goruntu:
        return hazirlama_donusumu(cfg)(goruntu)


def sonucu_yazdir(sonuc: dict) -> None:
    print(f"Bitki modeli    : {sonuc['plant_id']} ({sonuc['model_version']})")
    print(f"Görüntü         : {Path(sonuc['goruntu']).name}")
    print(f"Tahmin          : {sonuc['tahmin']}")
    if sonuc.get("kategori_adi"):
        print(f"Kategori        : {sonuc['kategori_adi']}")
    print(f"Güven           : %{sonuc['guven'] * 100:.2f}")
    print(f"İkinci olasılık : {sonuc['ikinci_tahmin']}")
    print(f"İkinci güven    : %{sonuc['ikinci_guven'] * 100:.2f}")
    print(f"Güven farkı     : %{sonuc['guven_farki'] * 100:.2f}")
    print(f"Güven eşiği     : %{sonuc['guven_esigi'] * 100:.0f}")
    print(f"Karar           : {sonuc['karar'].upper()}")
    if sonuc.get("uyari"):
        print(f"UYARI           : {sonuc['uyari']}")


def main(argv=None) -> int:
    konsolu_utf8_yap()
    ayrisici = argparse.ArgumentParser(description="Tek görüntü tahmini (uzman model registry'den yüklenir)")
    ayrisici.add_argument("--plant", help="Bitki kimliği (örn. asma, kahve). Verilmezse router denenir.")
    ayrisici.add_argument("--image", required=True, help="Görüntü dosyası")
    ayrisici.add_argument("--version", default=None, help="Model sürümü (varsayılan: aktif model)")
    ayrisici.add_argument("--registry", default=None, help="Alternatif model_registry.json yolu")
    ayrisici.add_argument("--cpu", action="store_true", help="GPU varsa bile CPU kullan")
    ayrisici.add_argument("--json", action="store_true", help="Sonucu JSON olarak yazdır")
    args = ayrisici.parse_args(argv)
    cihaz = "cpu" if args.cpu else "auto"
    try:
        if args.plant:
            sonuc = tahmin_et(args.plant, args.image, args.version, args.registry, cihaz)
        else:
            from src import router
            sonuc = router.otomatik_tahmin(args.image, args.registry, cihaz)
    except (ProjeHatasi, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    else:
        sonucu_yazdir(sonuc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
