"""Ortak test yardımcıları. Gerçek veri seti kopyalanmaz; küçük sentetik veriler kullanılır."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.config import yapilandirma_olustur  # noqa: E402


def ornek_ayar(tmp_path: Path, **degisiklik) -> dict:
    ham = {
        "plant_id": "deneme",
        "display_name": "Deneme Bitkisi",
        "split_csv": str(tmp_path / "bolumler.csv"),
        "classes": ["a", "b", "c"],
        "turkish_class_names": {"a": "Sınıf A", "b": "Sınıf B", "c": "Sınıf C"},
        "raw_image_column": "dosya_yolu",
        "label_column": "sinif_indeksi",
        "group_column": "benzerlik_grubu",
        "split_column": "bolum",
        "train_split_name": "egitim",
        "validation_split_name": "dogrulama",
        "test_split_name": "test",
        "output_model_directory": str(tmp_path / "modeller"),
        "report_directory": str(tmp_path / "raporlar"),
        "prepared_image_directory": str(tmp_path / "hazir"),
        "registry_path": str(tmp_path / "registry.json"),
        "image_size": 32,
        "batch_size": 4,
        "preprocessing": {"crop_leaf": False, "pad_to_square": True},
    }
    ham.update(degisiklik)
    return ham


@pytest.fixture
def cfg(tmp_path):
    return yapilandirma_olustur(ornek_ayar(tmp_path))


def sentetik_tablo(tmp_path: Path, bolum_basina: int = 3, resim_yaz: bool = True) -> pd.DataFrame:
    """3 sınıflı, grup sızıntısı olmayan küçük sentetik tablo."""
    satirlar, grup = [], 0
    for bolum in ("egitim", "dogrulama", "test"):
        for sinif in range(3):
            for i in range(bolum_basina):
                yol = tmp_path / "ham" / f"{bolum}_{sinif}_{i}.png"
                if resim_yaz:
                    yol.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (48, 40), (40 * sinif + 20, 120, 60)).save(yol)
                satirlar.append({"dosya_yolu": str(yol), "sinif_indeksi": sinif,
                                 "benzerlik_grubu": grup, "bolum": bolum})
                grup += 1
    return pd.DataFrame(satirlar)
