"""Sorun türü başlıkları (kategori): sınıf bilgisi, tahmin çıktısı, kategori bazlı rapor."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import ornek_ayar
from src import evaluate, evaluation, predict, registry
from src.config import (KATEGORILER, PROJE_KOKU, SinifBilgisi, kategorileri_dogrula, sinif_bilgisi_yukle,
                        yapilandirma_olustur, yukle)
from src.hatalar import KayitDefteriHatasi, YapilandirmaHatasi
from test_deneysel_siniflar import _model_kaydet


def test_kategorileri_dogrula_sirayi_korur():
    sonuc = kategorileri_dogrula(["a", "b", "c"], {"c": "zararli", "a": "saglikli", "b": "besin_eksikligi"})
    assert sonuc == ["saglikli", "besin_eksikligi", "zararli"]


@pytest.mark.parametrize("kategoriler,beklenen", [
    ({"a": "saglikli", "b": "zararli"}, "kategorisi yazılmamış"),            # c eksik
    ({"a": "saglikli", "b": "zararli", "c": "bocek"}, "geçersiz kategori"),   # yazım hatası
    ({"a": "saglikli", "b": "zararli", "c": "zararli", "x": "zararli"}, "tanımsız sınıf"),
    (["a"], "sözlüğü olmalı"),
])
def test_hatali_kategori_acik_hata_verir(kategoriler, beklenen):
    with pytest.raises(YapilandirmaHatasi, match=beklenen):
        kategorileri_dogrula(["a", "b", "c"], kategoriler)


def test_sinif_bilgisi_kategori_olmadan_eskisi_gibi(tmp_path):
    cfg = yukle(PROJE_KOKU / "configs" / "kahve.yaml")  # kahvede kategori yok
    assert sinif_bilgisi_yukle(cfg).kategoriler is None


def test_sinif_bilgisi_json_kategorileri_okur(tmp_path):
    bilgi = {"sinif_listesi": ["a", "b"], "turkce_sinif_adlari": {"a": "A", "b": "B"},
             "kategoriler": {"b": "zararli", "a": "saglikli"}}
    yol = tmp_path / "sinif.json"
    yol.write_text(json.dumps(bilgi), encoding="utf-8")
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path, classes=None, turkish_class_names=None, class_info_json=str(yol)))
    assert sinif_bilgisi_yukle(cfg).kategoriler == ["saglikli", "zararli"]


def test_kategori_bazli_sonuclar_tam_sinif_ve_tur_dogrulugu():
    # sınıflar: 0 saglikli | 1 azot | 2 potasyum (ikisi besin eksikliği) | 3 akar (zararlı)
    siniflar = SinifBilgisi(["s", "n", "k", "m"], ["S", "N", "K", "M"],
                            ["saglikli", "besin_eksikligi", "besin_eksikligi", "zararli"])
    gercek = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    tahmin = np.array([0, 3, 1, 2, 1, 3, 3, 3, 0])   # azot->potasyum: tam sınıf yanlış AMA tür doğru
    df = pd.DataFrame({"gercek_sinif_indeksi": gercek, "tahmin_sinif_indeksi": tahmin})
    t = evaluation.kategori_bazli_sonuclar(df, siniflar).set_index("kategori")
    assert list(t.index) == ["saglikli", "zararli", "besin_eksikligi"]  # KATEGORILER sırası
    assert t.loc["besin_eksikligi", "destek"] == 4 and t.loc["besin_eksikligi", "tam_sinif_dogru"] == 1
    assert t.loc["besin_eksikligi", "tur_dogru"] == 3   # 1 tam doğru + azot<->potasyum karışıklığı 2 (tür yine doğru); 1'i akar sanıldı
    assert t.loc["zararli", "tam_sinif_dogru"] == 2 and t.loc["saglikli", "tam_sinif_dogru"] == 1
    assert (t["tur_dogruluk"] >= t["tam_sinif_dogruluk"]).all()
    assert (t["tur_alt_sinir95"] <= t["tur_dogruluk"]).all()
    assert t.loc["besin_eksikligi", "uyari"] != ""  # destek < 20


def test_kategori_yoksa_acik_hata():
    with pytest.raises(ValueError, match="kategorileri tanımlı değil"):
        evaluation.kategori_bazli_sonuclar(pd.DataFrame({"gercek_sinif_indeksi": [0], "tahmin_sinif_indeksi": [0]}),
                                           SinifBilgisi(["a", "b"], ["A", "B"]))


def test_predict_kategori_cikarir_ve_yazdirir(tmp_path, capsys):
    reg, resim = _model_kaydet(tmp_path, None)
    veri = registry.yukle(reg)
    veri["models"][0]["class_categories"] = ["saglikli", "zararli", "besin_eksikligi"]
    registry.kaydet(veri, reg)
    sonuc = predict.tahmin_et("deneme", resim, "v-test", reg, "cpu")
    beklenen = veri["models"][0]["class_categories"][sonuc["tahmin_indeksi"]]
    assert sonuc["kategori"] == beklenen and sonuc["kategori_adi"] == KATEGORILER[beklenen]
    predict.sonucu_yazdir(sonuc)
    assert "Kategori        : " + KATEGORILER[beklenen] in capsys.readouterr().out


def test_predict_kategorisiz_model_eskisi_gibi(tmp_path, capsys):
    reg, resim = _model_kaydet(tmp_path, None)
    sonuc = predict.tahmin_et("deneme", resim, "v-test", reg, "cpu")
    assert sonuc["kategori"] is None and sonuc["kategori_adi"] is None
    predict.sonucu_yazdir(sonuc)
    assert "Kategori" not in capsys.readouterr().out


def test_kayitli_sonuctan_kategori_ozeti(tmp_path):
    reg, _ = _model_kaydet(tmp_path, None)
    rapor = tmp_path / "rapor"
    rapor.mkdir()
    pd.DataFrame({"gercek_sinif_indeksi": [0, 1, 2, 2], "tahmin_sinif_indeksi": [0, 2, 2, 1]}).to_csv(
        rapor / "04_model_test_sonuclari.csv", index=False)
    veri = registry.yukle(reg)
    veri["models"][0].update({"class_categories": ["saglikli", "besin_eksikligi", "besin_eksikligi"],
                              "report_directory": str(rapor)})
    registry.kaydet(veri, reg)
    mesajlar = []
    tablo = evaluate.kategori_ozeti_kayitli("deneme", "v-test", reg, mesajlar.append)
    assert (rapor / "04_kategori_bazli_sonuclar.csv").exists()
    be = tablo.set_index("kategori").loc["besin_eksikligi"]
    assert be["destek"] == 3 and be["tam_sinif_dogru"] == 1 and be["tur_dogru"] == 3  # tür hep doğru
    assert any("Besin eksikliği" in m for m in mesajlar)


def test_kayitli_ozet_kategori_yoksa_veya_rapor_yoksa_hata(tmp_path):
    reg, _ = _model_kaydet(tmp_path, None)
    with pytest.raises(KayitDefteriHatasi, match="kategorileri yok"):
        evaluate.kategori_ozeti_kayitli("deneme", "v-test", reg, lambda *_: None)
    veri = registry.yukle(reg)
    veri["models"][0].update({"class_categories": ["saglikli", "zararli", "zararli"],
                              "report_directory": str(tmp_path / "yok")})
    registry.kaydet(veri, reg)
    with pytest.raises(KayitDefteriHatasi, match="test sonucu bulunamadı"):
        evaluate.kategori_ozeti_kayitli("deneme", "v-test", reg, lambda *_: None)
