"""Az örnekli (deneysel) sınıflar: bu sınıflar tahmin edilirse karar her zaman 'incelemeye yönlendirildi'."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
import torch

from conftest import ornek_ayar
from src import evaluation, predict, registry
from src.config import PROJE_KOKU, SinifBilgisi, deneysel_sinif_indeksleri, yapilandirma_olustur, yukle
from src.hatalar import YapilandirmaHatasi
from src.models import checkpoint_kaydet, model_olustur


def test_config_alani_varsayilan_bos_ve_dogrulanir(tmp_path):
    assert yapilandirma_olustur(ornek_ayar(tmp_path)).low_reliability_classes is None
    assert yapilandirma_olustur(ornek_ayar(tmp_path, low_reliability_classes=["a"])).low_reliability_classes == ["a"]
    for kotu in ("a", ["a", "a"], [1], [""]):
        with pytest.raises(YapilandirmaHatasi, match="low_reliability_classes"):
            yapilandirma_olustur(ornek_ayar(tmp_path, low_reliability_classes=kotu))


def test_deneysel_sinif_indeksleri():
    assert deneysel_sinif_indeksleri(["a", "b", "c"], None) == []
    assert deneysel_sinif_indeksleri(["a", "b", "c"], []) == []
    assert deneysel_sinif_indeksleri(["a", "b", "c"], ["c", "a"]) == [2, 0]
    with pytest.raises(YapilandirmaHatasi, match="tanımsız"):
        deneysel_sinif_indeksleri(["a", "b"], ["x"])


def test_gercek_domates_yaml_deneysel_siniflari_gecerli():
    cfg = yukle(PROJE_KOKU / "configs" / "domates.yaml")
    from src.config import sinif_bilgisi_yukle
    idx = deneysel_sinif_indeksleri(sinif_bilgisi_yukle(cfg).sinif_adlari, cfg.low_reliability_classes)
    assert sorted(idx) == [1, 2, 5, 6]  # jas_mit, k, n, n_k


def test_degerlendirme_deneysel_tahmini_otomatik_saymaz():
    siniflar = SinifBilgisi(["a", "b", "c"], ["A", "B", "C"])
    olasilik = np.array([[0.95, 0.03, 0.02],   # a: yüksek güven, normal sınıf -> otomatik
                         [0.02, 0.03, 0.95],   # c: yüksek güven AMA deneysel -> incelemeye
                         [0.40, 0.35, 0.25]])  # düşük güven -> incelemeye
    gercek = np.array([0, 2, 0])
    tablo = pd.DataFrame({"x": [1, 2, 3]})
    normal = evaluation.tahmin_tablosu_olustur(tablo, olasilik, gercek, siniflar, 0.7)
    assert normal["sonuc_turu"].tolist() == [evaluation.OTOMATIK, evaluation.OTOMATIK, evaluation.INCELEME]
    kuralli = evaluation.tahmin_tablosu_olustur(tablo, olasilik, gercek, siniflar, 0.7, [2])
    assert kuralli["sonuc_turu"].tolist() == [evaluation.OTOMATIK, evaluation.INCELEME, evaluation.INCELEME]
    assert kuralli["deneysel_sinif_tahmini"].tolist() == [False, True, False]
    ozet = evaluation.ozet_metrikleri(kuralli, siniflar, 0.7)
    assert ozet["deneysel_sinif_tahmini_sayisi"] == 1 and ozet["otomatik_sonuc_sayisi"] == 1


def _model_kaydet(tmp_path, deneysel):
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path))
    siniflar = SinifBilgisi(["a", "b", "c"], ["Sınıf A", "Sınıf B", "Sınıf C"])
    torch.manual_seed(0)
    model = model_olustur("resnet18", 3)
    yol = tmp_path / "modeller" / "deneme.pt"
    yol.parent.mkdir()
    checkpoint_kaydet(yol, model, 1, 0.5, 0.8, siniflar, cfg, 2, "v-test")
    reg = tmp_path / "registry.json"
    kayit = {
        "plant_id": "deneme", "model_version": "v-test", "model_path": str(yol), "architecture": "resnet18",
        "class_count": 3, "class_names": siniflar.sinif_adlari, "turkish_class_names": siniflar.turkce_adlar,
        "image_size": 32, "confidence_threshold": 0.0, "validation_accuracy": 0.8, "test_accuracy": None,
        "weighted_f1": None, "group_based_test_accuracy": None, "config_path": None, "status": "aday"}
    if deneysel is not None:
        kayit["low_reliability_classes"] = deneysel
    registry.kayit_ekle(kayit, reg)
    resim = tmp_path / "ornek.jpg"
    Image.new("RGB", (60, 40), (30, 160, 60)).save(resim)
    return reg, resim


def test_predict_deneysel_sinif_esik_gecse_bile_incelemeye_yonlendirir(tmp_path):
    reg, resim = _model_kaydet(tmp_path, None)
    ilk = predict.tahmin_et("deneme", resim, "v-test", reg, "cpu")
    assert ilk["otomatik"] is True and ilk["uyari"] is None  # eşik 0 -> normalde otomatik

    veri = registry.yukle(reg)
    veri["models"][0]["low_reliability_classes"] = [ilk["tahmin_sinif_adi"]]
    registry.kaydet(veri, reg)
    ikinci = predict.tahmin_et("deneme", resim, "v-test", reg, "cpu")
    assert ikinci["otomatik"] is False and ikinci["karar"] == evaluation.INCELEME
    assert ikinci["deneysel_sinif"] is True and "DENEYSEL" in ikinci["uyari"]
    assert ikinci["guven"] >= ikinci["guven_esigi"]  # güven eşiği geçilmişti, yine de incelemeye gitti


def test_predict_deneysel_olmayan_sinif_etkilenmez(tmp_path, capsys):
    reg, resim = _model_kaydet(tmp_path, ["bu_sinif_tahmin_edilmez_zaten_var_ama_baska"])
    sonuc = predict.tahmin_et("deneme", resim, "v-test", reg, "cpu")
    assert sonuc["otomatik"] is True and sonuc["deneysel_sinif"] is False
    predict.sonucu_yazdir(sonuc)
    assert "UYARI" not in capsys.readouterr().out
