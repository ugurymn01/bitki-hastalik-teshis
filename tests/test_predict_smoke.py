"""Tek görüntü tahmin smoke testi: rastgele ağırlıklı küçük sentetik model, geçici registry."""
import pytest
import torch
from PIL import Image

from conftest import ornek_ayar
from src import predict, registry
from src.config import yapilandirma_olustur
from src.hatalar import EgitimHatasi, KayitDefteriHatasi
from src.models import checkpoint_kaydet, model_olustur
from src.config import SinifBilgisi


@pytest.fixture
def kayitli_model(tmp_path):
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path))
    siniflar = SinifBilgisi(["a", "b", "c"], ["Sınıf A", "Sınıf B", "Sınıf C"])
    torch.manual_seed(0)
    model = model_olustur("resnet18", 3)
    yol = tmp_path / "modeller" / "deneme.pt"
    yol.parent.mkdir()
    checkpoint_kaydet(yol, model, 1, 0.5, 0.8, siniflar, cfg, 2, "v-test")
    reg = tmp_path / "registry.json"
    registry.kayit_ekle({
        "plant_id": "deneme", "model_version": "v-test", "model_path": str(yol), "architecture": "resnet18",
        "class_count": 3, "class_names": siniflar.sinif_adlari, "turkish_class_names": siniflar.turkce_adlar,
        "image_size": 32, "confidence_threshold": 0.7, "validation_accuracy": 0.8, "test_accuracy": None,
        "weighted_f1": None, "group_based_test_accuracy": None, "config_path": None, "status": "aktif",
    }, reg)
    resim = tmp_path / "ornek.jpg"
    Image.new("RGB", (60, 40), (30, 160, 60)).save(resim)
    return reg, resim


def test_tahmin_alanlari_ve_tutarlilik(kayitli_model):
    reg, resim = kayitli_model
    sonuc = predict.tahmin_et("deneme", resim, registry_yolu=reg, cihaz_tercihi="cpu")
    for alan in ("tahmin", "guven", "ikinci_tahmin", "ikinci_guven", "guven_farki", "karar"):
        assert alan in sonuc
    assert sonuc["tahmin"] in ("Sınıf A", "Sınıf B", "Sınıf C") and sonuc["ikinci_tahmin"] != sonuc["tahmin"]
    assert 0 < sonuc["ikinci_guven"] <= sonuc["guven"] <= 1
    assert sonuc["guven_farki"] == pytest.approx(sonuc["guven"] - sonuc["ikinci_guven"])
    assert sum(sonuc["olasiliklar"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sonuc["karar"] == ("Otomatik sonuç" if sonuc["guven"] >= 0.7 else "İncelemeye yönlendirildi")


def test_olmayan_gorsel_ve_olmayan_bitki(kayitli_model, tmp_path):
    reg, resim = kayitli_model
    with pytest.raises(FileNotFoundError):
        predict.tahmin_et("deneme", tmp_path / "yok.jpg", registry_yolu=reg)
    with pytest.raises(KayitDefteriHatasi):
        predict.tahmin_et("domates", resim, registry_yolu=reg)


def test_bozuk_goruntu_anlasilir_hata(kayitli_model, tmp_path):
    reg, _ = kayitli_model
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"bu bir resim degil")
    with pytest.raises(EgitimHatasi, match="okunamadı"):
        predict.tahmin_et("deneme", bozuk, registry_yolu=reg, cihaz_tercihi="cpu")


def test_cli_cikis_kodlari(kayitli_model, capsys):
    reg, resim = kayitli_model
    assert predict.main(["--plant", "deneme", "--image", str(resim), "--registry", str(reg), "--cpu"]) == 0
    assert "Karar" in capsys.readouterr().out
    assert predict.main(["--plant", "yok", "--image", str(resim), "--registry", str(reg)]) == 2
