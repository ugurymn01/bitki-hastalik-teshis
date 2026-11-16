"""Dış doğrulama: model seçiminde kullanılmayan, yalnızca raporlanan küme (küçük CPU denemesi)."""
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from conftest import ornek_ayar, sentetik_tablo
from src import evaluate, registry, training
from src.config import yapilandirma_olustur
from src.hatalar import VeriGuvenligiHatasi


def _egit(tmp_path, **ek):
    tablo = sentetik_tablo(tmp_path)
    tablo.to_csv(tmp_path / "bolumler.csv", index=False)
    cfg = yapilandirma_olustur(ornek_ayar(
        tmp_path, pretrained=False, batch_size=3, stage1_epochs=1, fine_tune_epochs=1, **ek))
    sonuc = training.egit(cfg, "dis", cihaz_tercihi="cpu", log=lambda *_: None)
    yaml_yolu = tmp_path / "deneme.yaml"
    yaml_yolu.write_text(yaml.safe_dump(cfg.sozluk(), allow_unicode=True), encoding="utf-8")
    veri = registry.yukle(cfg.registry_yolu())
    for k in veri["models"]:
        k["config_path"] = str(yaml_yolu)
    registry.kaydet(veri, cfg.registry_yolu())
    return cfg, sonuc["model_version"], tablo


def _dis_csv(tmp_path, egitim_tablosu: pd.DataFrame) -> str:
    satirlar = []
    for i, satir in egitim_tablosu[egitim_tablosu["bolum"] == "egitim"].head(3).iterrows():
        kopya = tmp_path / "dis" / f"kopya_{i}.png"
        kopya.parent.mkdir(exist_ok=True)
        kopya.write_bytes(open(satir["dosya_yolu"], "rb").read())  # eğitimdeki görüntünün aynısı (sızıntı)
        satirlar.append({"dosya_yolu": str(kopya), "sinif_indeksi": int(satir["sinif_indeksi"])})
    for i in range(3):  # eğitimle ilgisiz, gürültü görüntüleri
        yol = tmp_path / "dis" / f"yeni_{i}.png"
        Image.fromarray(np.random.default_rng(100 + i).integers(0, 255, (40, 48, 3), dtype=np.uint8)).save(yol)
        satirlar.append({"dosya_yolu": str(yol), "sinif_indeksi": i})
    yol = tmp_path / "dis_dogrulama.csv"
    pd.DataFrame(satirlar).to_csv(yol, index=False)
    return str(yol)


def test_dis_dogrulama_raporlanir_ve_egitime_yakinlar_isaretlenir(tmp_path):
    tablo = sentetik_tablo(tmp_path)
    csv_yolu = _dis_csv(tmp_path, tablo)
    cfg, surum, _ = _egit(tmp_path, external_validation_csv=csv_yolu)

    ozet = evaluate.dis_dogrulama_degerlendir("deneme", surum, cfg.registry_yolu(), "cpu", log=lambda *_: None)
    assert ozet["tum_goruntuler"]["goruntu_sayisi"] == 6
    assert ozet["egitimle_yakin_goruntu_sayisi"] == 3          # eğitimin kopyaları işaretlendi
    assert ozet["egitimle_yakin_haric_temiz"]["goruntu_sayisi"] == 3
    assert "model/eşik seçiminde kullanılmaz" in ozet["uyari"]

    rapor = cfg.rapor_klasoru() / surum
    for dosya in ("05_dis_dogrulama_sonuclari.csv", "05_dis_dogrulama_sinif_bazli.csv", "05_dis_dogrulama_ozeti.json"):
        assert (rapor / dosya).exists(), dosya
    sonuc = pd.read_csv(rapor / "05_dis_dogrulama_sonuclari.csv")
    assert int(sonuc["egitimle_yakin"].sum()) == 3
    k = registry.kayit_bul("deneme", surum, cfg.registry_yolu())
    assert k["external_validation"]["n"] == 6 and k["external_validation"]["near_training_count"] == 3
    assert k["test_accuracy"] is None  # dış doğrulama test sonucunu doldurmaz / test kümesine dokunmaz


def test_dis_dogrulama_tanimsizsa_acik_hata(tmp_path):
    cfg, surum, _ = _egit(tmp_path)
    with pytest.raises(VeriGuvenligiHatasi, match="external_validation_csv"):
        evaluate.dis_dogrulama_degerlendir("deneme", surum, cfg.registry_yolu(), "cpu", log=lambda *_: None)


def test_evaluate_egitimde_kullanilan_bolme_degisirse_durur(tmp_path):
    cfg, surum, tablo = _egit(tmp_path)
    kayit = registry.kayit_bul("deneme", surum, cfg.registry_yolu())
    assert kayit["data_info"]["split_csv_sha256"]
    (tmp_path / "bolumler.csv").write_text(
        (tmp_path / "bolumler.csv").read_text(encoding="utf-8") + "\n", encoding="utf-8")  # bölme dosyası değişti
    from src.hatalar import KayitDefteriHatasi
    with pytest.raises(KayitDefteriHatasi, match="SHA256"):
        evaluate.degerlendir("deneme", surum, registry_yolu=cfg.registry_yolu(), cihaz_tercihi="cpu",
                             log=lambda *_: None)
