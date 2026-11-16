"""Ortak eğitim komutu.

Kullanım:
    python src/train.py --config configs/kahve.yaml
    python src/train.py --config configs/asma.yaml
    python src/train.py --config configs/kahve.yaml --veri-kontrol    (eğitmeden yalnızca veri kontrolü)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, reporting
from src.hatalar import ProjeHatasi, konsolu_utf8_yap


def main(argv=None) -> int:
    konsolu_utf8_yap()
    ayrisici = argparse.ArgumentParser(description="Bitki başına uzman model eğitimi (YAML ile)")
    ayrisici.add_argument("--config", required=True, help="Bitki YAML dosyası (örn. configs/kahve.yaml)")
    ayrisici.add_argument("--retrain-stage1", action="store_true",
                          help="Kayıtlı birinci aşama modeli olsa bile yeniden eğit")
    ayrisici.add_argument("--version-tag", default=None, help="Sürüm adına eklenecek etiket")
    ayrisici.add_argument("--veri-kontrol", action="store_true",
                          help="Eğitim yapmadan yalnızca veri güvenliği kontrolü ve veri raporları")
    ayrisici.add_argument("--shortcut-check", action="store_true",
                          help="Eğitim yapmadan kısayol testi: yaprağa bakmayan genel parlaklık/renk sayılarıyla "
                               "sınıflar ne kadar ayrılabiliyor? (bölme CSV'sindeki gruplara duyarlı)")
    ayrisici.add_argument("--cpu", action="store_true", help="GPU varsa bile CPU kullan")
    args = ayrisici.parse_args(argv)

    try:
        cfg = config.yukle(args.config)
        if args.shortcut_check:
            from src import kisayol
            from src.datasets import bolum_tablosunu_yukle, etiketleri_coz
            siniflar = config.sinif_bilgisi_yukle(cfg)
            tablo = etiketleri_coz(bolum_tablosunu_yukle(cfg), cfg, siniflar)
            adlar = [siniflar.turkce_adlar[i] for i in tablo["_etiket"]]
            sonuc = kisayol.kisayol_testi(tablo[cfg.raw_image_column].tolist(), adlar,
                                          tablo[cfg.group_column].tolist())
            klasor = reporting.rapor_klasoru(cfg, "veri_kontrol")
            kisayol.ozeti_yazdir(sonuc)
            json_yolu, csv_yolu = kisayol.rapor_yaz(sonuc, klasor, "03")
            print(f"Rapor: {json_yolu}\nÇift tablosu: {csv_yolu}")
            return 0
        if args.veri_kontrol:
            from src.training import veri_hazirla_ve_dogrula
            siniflar = config.sinif_bilgisi_yukle(cfg)
            if cfg.role == "router":
                from src import router
                router.veri_hazir_mi_kontrol_et(cfg)
            klasor = reporting.rapor_klasoru(cfg, "veri_kontrol")
            tablo, _, _ = veri_hazirla_ve_dogrula(cfg, siniflar, klasor)
            print(f"Veri kontrolü başarılı: {len(tablo)} görüntü, {siniflar.sayi} sınıf. Rapor: {klasor}")
            return 0
        from src.training import egit
        sonuc = egit(cfg, args.version_tag, True if args.retrain_stage1 else None,
                     "cpu" if args.cpu else "auto")
    except (ProjeHatasi, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    print(f"\nEğitim tamamlandı: {sonuc['model_path']}\nDurum: {sonuc['status']} | "
          f"Eşik: %{sonuc['confidence_threshold'] * 100:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
