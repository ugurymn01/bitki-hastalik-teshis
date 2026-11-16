"""Demo için gereken model dosyalarını tek bir zip'e toplar ya da eksik olanları listeler.

Modeller GitHub'a konmaz (.gitignore). Demo yalnızca her bitkinin seçili tek modelini kullanır (uygulama/model_secimi.py).

Kullanım (proje klasöründen):
    python uygulama/demo_modelleri.py                 # demo_modelleri.zip üretir (bulut sürücüye yüklemek için)
    python uygulama/demo_modelleri.py --kontrol       # zip'i açtıktan sonra: eksik model dosyası var mı?

Zip içindeki yollar proje köküne göredir (modeller/<bitki>/...). Zip'i proje klasörüne açın.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_secimi  # noqa: E402

ZIP_YOLU = KOK / "demo_modelleri.zip"


def gereken_dosyalar():
    kayit = json.loads((KOK / "model_registry.json").read_text(encoding="utf-8"))
    return {pid: m["model_path"] for pid, m in sorted(model_secimi.sec(kayit["models"]).items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kontrol", action="store_true", help="eksik model dosyalarını listele (zip üretme)")
    ap.add_argument("--uzerine-yaz", action="store_true", help="demo_modelleri.zip varsa üzerine yaz")
    a = ap.parse_args()

    dosyalar = gereken_dosyalar()
    eksik = {pid: yol for pid, yol in dosyalar.items() if not (KOK / yol).is_file()}

    if a.kontrol:
        print(f"{len(dosyalar)} bitki için model gerekiyor.")
        for pid, yol in dosyalar.items():
            print(f"  {'EKSİK' if pid in eksik else 'var  '}  {pid:18s} {yol}")
        if eksik:
            print(f"\n{len(eksik)} model dosyası eksik. demo_modelleri.zip'i proje klasörüne açın.")
            return 1
        print("\nHepsi yerinde, demo çalıştırılabilir.")
        return 0

    if eksik:
        print("Zip üretilemedi, şu model dosyaları bu bilgisayarda yok:")
        for pid, yol in eksik.items():
            print(f"  {pid}: {yol}")
        return 1
    if ZIP_YOLU.exists() and not a.uzerine_yaz:
        print(f"{ZIP_YOLU.name} zaten var. Üzerine yazmak için --uzerine-yaz ekleyin.")
        return 1

    toplam = 0
    # .pt dosyaları zaten sıkışmadığı için sıkıştırma yok (hızlı)
    with zipfile.ZipFile(ZIP_YOLU, "w", zipfile.ZIP_STORED) as z:
        for pid, yol in dosyalar.items():
            z.write(KOK / yol, arcname=Path(yol).as_posix())
            boyut = (KOK / yol).stat().st_size
            toplam += boyut
            print(f"  eklendi  {pid:18s} {boyut / 1048576:5.1f} MB  {yol}")
    print(f"\n{ZIP_YOLU} yazıldı ({toplam / 1048576:.0f} MB, {len(dosyalar)} model).")
    print("Bu dosyayı bulut sürücünüze yükleyin ve bağlantıyı README.md'deki TODO satırına yazın.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
