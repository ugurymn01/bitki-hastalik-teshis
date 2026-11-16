import json

import pytest

from src import registry
from src.hatalar import KayitDefteriHatasi


def kayit(plant="deneme", surum="v1", durum="aday", **ek):
    veri = {
        "plant_id": plant, "model_version": surum, "model_path": f"modeller/{plant}/{surum}.pt",
        "architecture": "resnet18", "class_count": 2, "class_names": ["a", "b"],
        "turkish_class_names": ["A", "B"], "image_size": 224, "confidence_threshold": 0.7,
        "validation_accuracy": 0.9, "test_accuracy": None, "weighted_f1": None,
        "group_based_test_accuracy": None, "created_at": "2026-01-01T00:00:00",
        "config_path": f"configs/{plant}.yaml", "status": durum,
    }
    veri.update(ek)
    return veri


def test_olmayan_registry_bos_doner(tmp_path):
    assert registry.yukle(tmp_path / "yok.json")["models"] == []


def test_yaz_oku_gidis_donus(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit(), yol)
    veri = json.loads(yol.read_text(encoding="utf-8"))
    assert veri["models"][0]["plant_id"] == "deneme" and veri["models"][0]["test_accuracy"] is None
    assert registry.kayit_bul("deneme", "v1", yol)["model_version"] == "v1"


def test_hicbir_yeni_model_kendiliginden_aktif_olmaz(tmp_path):
    yol = tmp_path / "r.json"
    assert registry.kayit_ekle(kayit(surum="v1"), yol)["status"] == "aday"  # ilk model dahil
    with pytest.raises(KayitDefteriHatasi, match="aktif model yok"):
        registry.kayit_bul("deneme", yol=yol)
    assert registry.kayit_bul("deneme", "v1", yol)["model_version"] == "v1"  # sürüm açıkça verilirse bulunur
    registry.aktif_yap("deneme", "v1", yol)
    assert registry.kayit_ekle(kayit(surum="v2"), yol)["status"] == "aday"
    assert registry.kayit_bul("deneme", yol=yol)["model_version"] == "v1"  # aday aktifin yerini almaz
    registry.aktif_yap("deneme", "v2", yol)
    assert registry.kayit_bul("deneme", yol=yol)["model_version"] == "v2"
    assert registry.kayit_bul("deneme", "v1", yol)["status"] == "arsiv"


def test_ilk_model_aktif_secenegi_acikca_istenirse(tmp_path):
    yol = tmp_path / "r.json"
    assert registry.kayit_ekle(kayit(surum="v1"), yol, ilk_model_aktif=True)["status"] == "aktif"


def test_durum_degistir_ve_not_ekler(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit(surum="v1", notes="ilk"), yol)
    registry.durum_degistir("deneme", "v1", "arsiv", "sızıntı şüphesi", yol)
    k = registry.kayit_bul("deneme", "v1", yol)
    assert k["status"] == "arsiv" and "ilk" in k["notes"] and "sızıntı şüphesi" in k["notes"]
    with pytest.raises(KayitDefteriHatasi):
        registry.durum_degistir("deneme", "v1", "bilinmeyen", yol=yol)


def test_alan_ekle_dolu_alanlarin_ustune_yazmaz(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit(surum="v1", validation_samples=50), yol)
    registry.alan_ekle("deneme", "v1", {"validation_samples": 999, "data_info": {"split_csv": "x.csv"}}, yol)
    k = registry.kayit_bul("deneme", "v1", yol)
    assert k["validation_samples"] == 50 and k["data_info"] == {"split_csv": "x.csv"}


def test_bitkiler_birbirinden_bagimsiz(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit("asma"), yol)
    registry.kayit_ekle(kayit("kahve"), yol)
    registry.kayit_ekle(kayit("domates"), yol)
    assert {k["plant_id"] for k in registry.kayitlar(None, yol)} == {"asma", "kahve", "domates"}
    assert len(registry.kayitlar("asma", yol)) == 1


def test_ayni_surum_iki_kez_eklenemez(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit(), yol)
    with pytest.raises(KayitDefteriHatasi, match="zaten kayıtlı"):
        registry.kayit_ekle(kayit(), yol)


def test_metrik_yalniz_bos_alanlari_doldurur(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit(validation_accuracy=0.9), yol)
    farklar = registry.metrik_guncelle("deneme", "v1", {"test_accuracy": 0.8, "validation_accuracy": 0.5}, yol)
    k = registry.kayit_bul("deneme", "v1", yol)
    assert k["test_accuracy"] == 0.8 and k["validation_accuracy"] == 0.9  # dolu değer korunur
    assert "validation_accuracy" in farklar


def test_eksik_alan_ve_gecersiz_durum_reddedilir(tmp_path):
    yol = tmp_path / "r.json"
    eksik = kayit()
    del eksik["weighted_f1"]
    with pytest.raises(KayitDefteriHatasi, match="weighted_f1"):
        registry.kayit_ekle(eksik, yol)
    with pytest.raises(KayitDefteriHatasi, match="durum"):
        registry.kayit_ekle(kayit(durum="belki"), yol)
    with pytest.raises(KayitDefteriHatasi, match="uzunlukları"):
        registry.kayit_ekle(kayit(class_count=3), yol)


def test_olmayan_bitki_anlasilir_hata(tmp_path):
    yol = tmp_path / "r.json"
    registry.kayit_ekle(kayit("asma"), yol)
    with pytest.raises(KayitDefteriHatasi, match="Kayıtlı bitkiler"):
        registry.kayit_bul("domates", yol=yol)


def test_bozuk_json_anlasilir_hata(tmp_path):
    yol = tmp_path / "r.json"
    yol.write_text("{bozuk", encoding="utf-8")
    with pytest.raises(KayitDefteriHatasi, match="bozuk"):
        registry.yukle(yol)


def test_gercek_registry_asma_ve_kahve_icerir():
    asma = registry.kayit_bul("asma")
    kahve = registry.kayit_bul("kahve")
    assert asma["class_count"] == 4 and abs(asma["test_accuracy"] - 0.97756) < 1e-4
    assert kahve["class_count"] == 9 and abs(kahve["test_accuracy"] - 0.85821) < 1e-4
    assert registry.mutlak_yol(asma["model_path"]).exists() and registry.mutlak_yol(kahve["model_path"]).exists()
