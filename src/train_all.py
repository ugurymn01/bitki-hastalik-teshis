"""configs/ içindeki uzman model ayarlarını bulur ve (istenirse) sırayla eğitir.

Örnekler:
    python src/train_all.py --dry-run
    python src/train_all.py --only kahve
    python src/train_all.py --skip-existing
    python src/train_all.py --changed
    python src/train_all.py --all

Her eğitim ayrı bir Python işleminde çalışır; bir eğitim (örn. CUDA hatasıyla) çökerse
diğerleri etkilenmez. Router ayarı varsayılan olarak dahil edilmez.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import registry
from src.config import CONFIG_KLASORU, PROJE_KOKU, Yapilandirma, config_dosyalarini_bul, yukle
from src.hatalar import ProjeHatasi, konsolu_utf8_yap

TRAIN_BETIGI = Path(__file__).resolve().parent / "train.py"


@dataclass
class PlanSatiri:
    plant_id: str
    config_yolu: Path
    eylem: str  # egit | atla | hata
    neden: str
    cfg: Yapilandirma | None = None


def _bitki_kayitlari(plant_id: str, registry_yolu) -> list[dict]:
    return registry.kayitlar(plant_id, registry_yolu)


def planla(config_klasoru: Path = CONFIG_KLASORU, registry_yolu=None, only: list[str] | None = None,
           hepsi: bool = False, mevcut_olani_atla: bool = False, degisenleri_calistir: bool = False,
           router_dahil: bool = False) -> list[PlanSatiri]:
    secim_var = bool(only) or hepsi or mevcut_olani_atla or degisenleri_calistir
    plan: list[PlanSatiri] = []
    for dosya in config_dosyalarini_bul(config_klasoru):
        try:
            cfg = yukle(dosya)
        except (ProjeHatasi, FileNotFoundError, ValueError) as hata:
            plan.append(PlanSatiri(dosya.stem, dosya, "hata", f"YAML okunamadı: {hata}"))
            continue
        pid = cfg.plant_id
        if cfg.role == "router" and not router_dahil and not (only and pid in only):
            plan.append(PlanSatiri(pid, dosya, "atla", "router ayarı (varsayılan olarak dahil değil)", cfg))
            continue
        if only and pid not in only and dosya.stem not in only:
            plan.append(PlanSatiri(pid, dosya, "atla", "--only listesinde yok", cfg))
            continue
        if not secim_var:
            plan.append(PlanSatiri(pid, dosya, "atla", "seçim bayrağı yok (--all/--only/--skip-existing/--changed)", cfg))
            continue

        kayitlar = _bitki_kayitlari(pid, registry_yolu)
        if mevcut_olani_atla and kayitlar:
            plan.append(PlanSatiri(pid, dosya, "atla", f"registry'de zaten {len(kayitlar)} model var", cfg))
            continue
        if degisenleri_calistir and kayitlar:
            son = kayitlar[-1]
            if son.get("config_hash") is None:
                plan.append(PlanSatiri(pid, dosya, "atla",
                                       "kayıtlı eski model (config özeti yok); değişiklik tespit edilemez", cfg))
                continue
            if son["config_hash"] == cfg.ozet_kodu():
                plan.append(PlanSatiri(pid, dosya, "atla", "ayar değişmemiş", cfg))
                continue
            plan.append(PlanSatiri(pid, dosya, "egit", "ayar son modelden beri değişmiş", cfg))
            continue
        neden = "registry'de modeli yok" if not kayitlar else "istendi"
        plan.append(PlanSatiri(pid, dosya, "egit", neden, cfg))
    return plan


def plani_yazdir(plan: list[PlanSatiri]) -> None:
    print("Yapılacak işler:")
    if not plan:
        print("  (configs/ klasöründe YAML bulunamadı)")
    for p in plan:
        simge = {"egit": "EĞİT ", "atla": "ATLA ", "hata": "HATA "}[p.eylem]
        print(f"  [{simge}] {p.plant_id:<12} {p.config_yolu.name:<16} -> {p.neden}")
        if p.eylem == "egit" and p.cfg is not None:
            c = p.cfg
            asama1 = c.mutlak(c.stage1_checkpoint) if c.stage1_checkpoint else None
            if asama1 is not None and asama1.exists() and not c.retrain_stage1:
                a1 = f"mevcut kontrol noktası kullanılacak ({asama1.name})"
            else:
                a1 = f"{c.stage1_epochs} epoch yeniden eğitilecek"
            print(f"      aşama 1: {a1} | ince ayar: en çok {c.fine_tune_epochs} epoch | "
                  f"mimari: {c.model_architecture}")
            print(f"      çıktı: {c.output_model_directory}/ (yeni sürümlü dosya; mevcut .pt'lere dokunulmaz) | "
                  f"raporlar: {c.report_directory}/<sürüm>/")


def calistir(plan: list[PlanSatiri]) -> list[dict]:
    sonuclar = []
    for p in plan:
        if p.eylem != "egit":
            sonuclar.append({"plant_id": p.plant_id, "sonuc": "ATLANDI" if p.eylem == "atla" else "HATA",
                             "ayrinti": p.neden, "sure_dk": 0.0})
            continue
        print(f"\n{'=' * 70}\n{p.plant_id} eğitimi başlıyor ({p.config_yolu.name})\n{'=' * 70}", flush=True)
        t0 = time.time()
        try:
            donus = subprocess.run([sys.executable, str(TRAIN_BETIGI), "--config", str(p.config_yolu)],
                                   cwd=str(PROJE_KOKU)).returncode
            sonuc = "BAŞARILI" if donus == 0 else "BAŞARISIZ"
            ayrinti = "" if donus == 0 else f"çıkış kodu {donus}"
        except OSError as hata:
            sonuc, ayrinti = "BAŞARISIZ", f"işlem başlatılamadı: {hata}"
        sonuclar.append({"plant_id": p.plant_id, "sonuc": sonuc, "ayrinti": ayrinti,
                         "sure_dk": (time.time() - t0) / 60})
    return sonuclar


def ozeti_yazdir(sonuclar: list[dict]) -> None:
    print("\nÖzet:")
    for s in sonuclar:
        print(f"  {s['plant_id']:<12} {s['sonuc']:<10} {s['sure_dk']:6.1f} dk  {s['ayrinti']}")


def main(argv=None) -> int:
    konsolu_utf8_yap()
    a = argparse.ArgumentParser(description="Uzman model configlerini toplu eğit")
    a.add_argument("--dry-run", action="store_true", help="Hiçbir eğitim başlatmadan yapılacakları göster")
    a.add_argument("--only", nargs="+", metavar="BİTKİ", help="Yalnızca bu bitkileri çalıştır")
    a.add_argument("--all", action="store_true", dest="hepsi", help="Bütün uzman configleri çalıştır")
    a.add_argument("--skip-existing", action="store_true", help="Registry'de modeli olanları atla")
    a.add_argument("--changed", action="store_true", help="Yalnızca modeli olmayan veya config'i değişenleri çalıştır")
    a.add_argument("--include-router", action="store_true", help="Router configini de dahil et")
    a.add_argument("--registry", default=None)
    a.add_argument("--configs", default=None, help="Config klasörü (varsayılan: configs/)")
    args = a.parse_args(argv)

    plan = planla(Path(args.configs) if args.configs else CONFIG_KLASORU, registry_yolu=args.registry, only=args.only, hepsi=args.hepsi,
                  mevcut_olani_atla=args.skip_existing, degisenleri_calistir=args.changed,
                  router_dahil=args.include_router)
    plani_yazdir(plan)
    secim_yok = not (args.only or args.hepsi or args.skip_existing or args.changed)
    if args.dry_run or secim_yok:
        print("\n" + ("--dry-run: hiçbir eğitim başlatılmadı." if args.dry_run else
                      "Seçim bayrağı verilmediği için hiçbir eğitim başlatılmadı."))
        return 0
    sonuclar = calistir(plan)
    ozeti_yazdir(sonuclar)
    return 1 if any(s["sonuc"] in ("BAŞARISIZ", "HATA") for s in sonuclar) else 0


if __name__ == "__main__":
    sys.exit(main())
