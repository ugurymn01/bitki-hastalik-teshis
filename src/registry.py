"""Merkezi model kayıt defteri (model_registry.json).

Durumlar: aktif (tahminde kullanılan), aday (yeni eğitilmiş, henüz terfi etmemiş), arsiv.
Yeni eğitilen HİÇBİR model (bir bitkinin ilk modeli dahil) kendiliğinden aktif olmaz:
test sonuçları, sızıntı kontrolü ve güven aralıkları incelendikten sonra bilinçli olarak
`python src/registry.py aktif-yap --plant X --surum V` ile terfi ettirilir.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJE_KOKU
from src.hatalar import KayitDefteriHatasi, konsolu_utf8_yap

VARSAYILAN_REGISTRY = PROJE_KOKU / "model_registry.json"
SEMA_SURUMU = 1
DURUMLAR = ("aktif", "aday", "arsiv")
METRIK_ALANLARI = ("validation_accuracy", "test_accuracy", "weighted_f1", "group_based_test_accuracy")
ZORUNLU_ALANLAR = (
    "plant_id", "model_version", "model_path", "architecture", "class_count", "class_names",
    "turkish_class_names", "image_size", "confidence_threshold", "validation_accuracy",
    "test_accuracy", "weighted_f1", "group_based_test_accuracy", "created_at", "config_path", "status",
)


def simdi() -> str:
    return datetime.now().isoformat(timespec="seconds")


def goreli_yol(yol: str | Path) -> str:
    """Proje içindeyse proje köküne göre, değilse mutlak yol (her zaman / ayracıyla)."""
    yol = Path(yol)
    try:
        return yol.resolve().relative_to(PROJE_KOKU).as_posix()
    except ValueError:
        return yol.as_posix()


def mutlak_yol(yol: str | Path) -> Path:
    yol = Path(yol)
    return yol if yol.is_absolute() else PROJE_KOKU / yol


def yukle(yol: str | Path | None = None) -> dict:
    yol = Path(yol or VARSAYILAN_REGISTRY)
    if not yol.exists():
        return {"schema_version": SEMA_SURUMU, "models": []}
    try:
        veri = json.loads(yol.read_text(encoding="utf-8"))
    except json.JSONDecodeError as hata:
        raise KayitDefteriHatasi(f"Registry dosyası bozuk JSON ({yol}): {hata}") from hata
    if not isinstance(veri, dict) or not isinstance(veri.get("models"), list):
        raise KayitDefteriHatasi(f"Registry biçimi geçersiz ('models' listesi yok): {yol}")
    return veri


def kaydet(veri: dict, yol: str | Path | None = None) -> None:
    """Geçici dosyaya yazıp yer değiştirir; yazma yarıda kesilirse registry bozulmaz."""
    yol = Path(yol or VARSAYILAN_REGISTRY)
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(yol.suffix + ".tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(gecici, yol)


def kayit_dogrula(kayit: dict) -> None:
    eksik = [a for a in ZORUNLU_ALANLAR if a not in kayit]
    if eksik:
        raise KayitDefteriHatasi(f"Registry kaydında eksik alanlar: {eksik}")
    if kayit["status"] not in DURUMLAR:
        raise KayitDefteriHatasi(f"Geçersiz durum: {kayit['status']!r}; geçerli: {DURUMLAR}")
    if kayit["class_count"] != len(kayit["class_names"]) or \
            kayit["class_count"] != len(kayit["turkish_class_names"]):
        raise KayitDefteriHatasi("class_count, class_names ve turkish_class_names uzunlukları uyuşmuyor.")


def kayitlar(plant_id: str | None = None, yol=None) -> list[dict]:
    tum = yukle(yol)["models"]
    return [k for k in tum if plant_id is None or k["plant_id"] == plant_id]


def kayit_ekle(kayit: dict, yol=None, ilk_model_aktif: bool = False) -> dict:
    """Yeni kayıt ekler. Varsayılan durum 'aday'dır; aktif yapmak ayrı ve bilinçli bir adımdır."""
    kayit = dict(kayit)
    kayit.setdefault("created_at", simdi())
    kayit.setdefault("status", "aday")
    kayit_dogrula(kayit)
    veri = yukle(yol)
    for k in veri["models"]:
        if k["plant_id"] == kayit["plant_id"] and k["model_version"] == kayit["model_version"]:
            raise KayitDefteriHatasi(
                f"Bu sürüm zaten kayıtlı: {kayit['plant_id']} / {kayit['model_version']}")
    aktif_var = any(k["plant_id"] == kayit["plant_id"] and k["status"] == "aktif"
                    for k in veri["models"])
    if ilk_model_aktif and not aktif_var and kayit["status"] == "aday":
        kayit["status"] = "aktif"
    veri["models"].append(kayit)
    kaydet(veri, yol)
    return kayit


def kayit_bul(plant_id: str, surum: str | None = None, yol=None) -> dict:
    """Sürüm verilmezse bitkinin aktif modelini döndürür."""
    adaylar = kayitlar(plant_id, yol)
    if not adaylar:
        bilinen = sorted({k["plant_id"] for k in kayitlar(None, yol)})
        raise KayitDefteriHatasi(
            f"'{plant_id}' için registry'de model yok. Kayıtlı bitkiler: {bilinen or 'hiçbiri'}. "
            f"Önce eğitin: python src/train.py --config configs/{plant_id}.yaml")
    if surum:
        for k in adaylar:
            if k["model_version"] == surum:
                return k
        raise KayitDefteriHatasi(
            f"'{plant_id}' için '{surum}' sürümü yok. Mevcut: {[k['model_version'] for k in adaylar]}")
    aktifler = [k for k in adaylar if k["status"] == "aktif"]
    if not aktifler:
        surumler = [f"{k['model_version']} ({k['status']})" for k in adaylar]
        raise KayitDefteriHatasi(
            f"'{plant_id}' için aktif model yok; mevcut sürümler: {surumler}. Sonuçları inceledikten sonra "
            f"terfi ettirin: python src/registry.py aktif-yap --plant {plant_id} --surum <sürüm> "
            f"(veya geçici olarak --version <sürüm> verin).")
    return aktifler[-1]


def metrik_guncelle(plant_id: str, surum: str, yeni: dict, yol=None) -> dict:
    """Yalnızca boş (null) metrikleri doldurur; dolu bir değerin üzerine yazmaz.

    Dolu değerden farklı bir ölçüm gelirse 'fark' sözlüğünde döndürülür.
    """
    veri = yukle(yol)
    for k in veri["models"]:
        if k["plant_id"] == plant_id and k["model_version"] == surum:
            farklar = {}
            for alan, deger in yeni.items():
                if deger is None:
                    continue
                if k.get(alan) is None:
                    k[alan] = deger
                elif isinstance(deger, (int, float)) and abs(k[alan] - deger) > 1e-4:
                    farklar[alan] = {"kayitli": k[alan], "yeni_olcum": deger}
            kaydet(veri, yol)
            return farklar
    raise KayitDefteriHatasi(f"Kayıt bulunamadı: {plant_id} / {surum}")


def aktif_yap(plant_id: str, surum: str, yol=None) -> None:
    veri = yukle(yol)
    hedef = [k for k in veri["models"] if k["plant_id"] == plant_id and k["model_version"] == surum]
    if not hedef:
        raise KayitDefteriHatasi(f"Kayıt bulunamadı: {plant_id} / {surum}")
    for k in veri["models"]:
        if k["plant_id"] == plant_id and k["status"] == "aktif":
            k["status"] = "arsiv"
    hedef[0]["status"] = "aktif"
    kaydet(veri, yol)


def durum_degistir(plant_id: str, surum: str, durum: str, not_metni: str | None = None, yol=None) -> None:
    """Bir sürümün durumunu değiştirir (aktif için aktif_yap kullanılır). İsteğe bağlı not ekler."""
    if durum not in DURUMLAR:
        raise KayitDefteriHatasi(f"Geçersiz durum: {durum!r}; geçerli: {DURUMLAR}")
    if durum == "aktif":
        aktif_yap(plant_id, surum, yol)
    veri = yukle(yol)
    for k in veri["models"]:
        if k["plant_id"] == plant_id and k["model_version"] == surum:
            k["status"] = durum
            if not_metni:
                k["notes"] = (k.get("notes", "") + " | " if k.get("notes") else "") + not_metni
            kaydet(veri, yol)
            return
    raise KayitDefteriHatasi(f"Kayıt bulunamadı: {plant_id} / {surum}")


def alan_ekle(plant_id: str, surum: str, alanlar: dict, yol=None) -> None:
    """Yalnızca kayıtta OLMAYAN veya null olan alanları ekler/doldurur; dolu alanların üzerine yazmaz."""
    veri = yukle(yol)
    for k in veri["models"]:
        if k["plant_id"] == plant_id and k["model_version"] == surum:
            for ad, deger in alanlar.items():
                if k.get(ad) is None:
                    k[ad] = deger
            kaydet(veri, yol)
            return
    raise KayitDefteriHatasi(f"Kayıt bulunamadı: {plant_id} / {surum}")


def _liste_yazdir(yol) -> None:
    kayit_listesi = kayitlar(None, yol)
    if not kayit_listesi:
        print("Registry boş.")
        return
    for k in kayit_listesi:
        test = k["test_accuracy"]
        print(f"{k['plant_id']:<10} {k['model_version']:<28} {k['status']:<6} "
              f"sınıf={k['class_count']:<3} eşik={k['confidence_threshold']:.2f} "
              f"doğrulama={k['validation_accuracy'] if k['validation_accuracy'] is None else round(k['validation_accuracy'], 4)} "
              f"test={'-' if test is None else round(test, 4)}")


def main(argv=None) -> int:
    konsolu_utf8_yap()
    ayrisici = argparse.ArgumentParser(description="Model registry yönetimi")
    alt = ayrisici.add_subparsers(dest="komut", required=True)
    alt.add_parser("listele", help="Kayıtları listeler")
    terfi = alt.add_parser("aktif-yap", help="Bir sürümü aktif model yapar")
    terfi.add_argument("--plant", required=True)
    terfi.add_argument("--surum", required=True)
    durum = alt.add_parser("durum", help="Bir sürümün durumunu değiştirir (aday/arsiv)")
    durum.add_argument("--plant", required=True)
    durum.add_argument("--surum", required=True)
    durum.add_argument("--durum", required=True, choices=DURUMLAR)
    durum.add_argument("--not", dest="not_metni", default=None, help="Kayda eklenecek açıklama")
    for p in alt.choices.values():
        p.add_argument("--registry", default=None)
    args = ayrisici.parse_args(argv)
    try:
        if args.komut == "listele":
            _liste_yazdir(args.registry)
        elif args.komut == "durum":
            durum_degistir(args.plant, args.surum, args.durum, args.not_metni, args.registry)
            print(f"{args.plant} / {args.surum} durumu: {args.durum}")
        else:
            aktif_yap(args.plant, args.surum, args.registry)
            print(f"{args.plant} / {args.surum} artık aktif.")
    except KayitDefteriHatasi as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
