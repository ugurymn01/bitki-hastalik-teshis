"""YAML'daki `hazirlik` bölümü: doğrulama, güvenli yazma ve prepare_dataset --config."""
import sys

import pytest
import yaml

from conftest import ornek_ayar
from src import hazirlik_yaz, prepare_dataset as pd_
from src.config import hazirlik_dogrula, yapilandirma_olustur
from src.hatalar import YapilandirmaHatasi

GECERLI = {"source": "veri/ham/sebze_verisi", "class_prefix": "tomato__",
           "similarity": {"dhash": 4, "phash": 8, "embedding": 0.96},
           "exclude_label_conflicts": True, "split_suffix": "_v1"}


# ------------------------------ doğrulama ------------------------------
def test_gecerli_hazirlik_kabul_edilir(tmp_path):
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path, hazirlik=GECERLI))
    assert cfg.hazirlik["similarity"]["embedding"] == 0.96
    assert yapilandirma_olustur(ornek_ayar(tmp_path)).hazirlik is None  # isteğe bağlı


@pytest.mark.parametrize("kotu,beklenen", [
    ({"kaynak": "x"}, "bilinmeyen anahtarlar"),
    ({"similarity": {"dhashh": 4}}, "bilinmeyen anahtarlar"),
    ({"similarity": {"dhash": 100}}, "dhash"),
    ({"similarity": {"embedding": 1.5}}, "embedding"),
    ({"exact_size": "256"}, "GENxYUK"),
    ({"min_edge": -1}, "min_edge"),
    ({"extensions": ".jpg"}, "extensions"),
    ({"exclude_label_conflicts": "evet"}, "true/false"),
    ({"source": 5}, "metin olmalı"),
])
def test_hatali_hazirlik_acik_hata_verir(tmp_path, kotu, beklenen):
    with pytest.raises(YapilandirmaHatasi, match=beklenen):
        yapilandirma_olustur(ornek_ayar(tmp_path, hazirlik=kotu))


def test_hazirlik_egitim_ozet_kodunu_degistirmez(tmp_path):
    a = yapilandirma_olustur(ornek_ayar(tmp_path))
    b = yapilandirma_olustur(ornek_ayar(tmp_path, hazirlik=GECERLI))
    assert a.ozet_kodu() == b.ozet_kodu()  # hazırlık kararı eğitimi etkilemez: 'değişti' sayılmasın


# ------------------------------ güvenli yazma ------------------------------
YAML_METNI = """# Önemli yorum: elle yazıldı
plant_id: deneme   # satır sonu yorumu
image_size: 32

# başka bir yorum
batch_size: 4
"""


def test_blok_eklenir_gerisi_harfi_harfine_ayni_kalir(tmp_path):
    yol = tmp_path / "bitki.yaml"
    yol.write_text(YAML_METNI, encoding="utf-8")
    sonuc = hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    yeni = yol.read_text(encoding="utf-8")
    assert sonuc["yazildi"] and yeni.startswith(YAML_METNI.rstrip("\n"))  # eski içerik ve yorumlar aynen duruyor
    assert "# Önemli yorum: elle yazıldı" in yeni and "# satır sonu yorumu" in yeni
    okunan = yaml.safe_load(yeni)
    assert okunan["hazirlik"] == GECERLI and okunan["image_size"] == 32 and okunan["batch_size"] == 4


def test_uygula_false_hicbir_sey_yazmaz_ama_farki_gosterir(tmp_path):
    yol = tmp_path / "bitki.yaml"
    yol.write_text(YAML_METNI, encoding="utf-8")
    sonuc = hazirlik_yaz.hazirlik_yaz(yol, GECERLI)  # varsayılan uygula=False
    assert sonuc["yazildi"] is False and yol.read_text(encoding="utf-8") == YAML_METNI
    assert "+hazirlik:" in sonuc["fark"] and "+  class_prefix: tomato__" in sonuc["fark"]


def test_mevcut_blok_degistirilir_digerleri_dokunulmaz(tmp_path):
    yol = tmp_path / "bitki.yaml"
    yol.write_text(YAML_METNI, encoding="utf-8")
    hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    yeni_ayar = dict(GECERLI, similarity={"dhash": 8, "phash": 12, "embedding": 0.0}, notlar="ikinci deneme")
    hazirlik_yaz.hazirlik_yaz(yol, yeni_ayar, uygula=True)
    metin = yol.read_text(encoding="utf-8")
    assert metin.count(hazirlik_yaz.BASLANGIC) == 1 and metin.count("hazirlik:") == 1  # çoğalmadı
    assert yaml.safe_load(metin)["hazirlik"]["notlar"] == "ikinci deneme"
    assert metin.startswith(YAML_METNI.rstrip("\n"))


def test_ayni_ayar_tekrar_yazilinca_degisiklik_yok(tmp_path):
    yol = tmp_path / "bitki.yaml"
    yol.write_text(YAML_METNI, encoding="utf-8")
    hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    ikinci = hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    assert ikinci["degisti"] is False and ikinci["yazildi"] is False


def test_isaretsiz_elle_yazilmis_hazirlik_ustune_yazilmaz(tmp_path):
    yol = tmp_path / "bitki.yaml"
    metin = YAML_METNI + "hazirlik:\n  source: elle/yazildi\n"
    yol.write_text(metin, encoding="utf-8")
    with pytest.raises(YapilandirmaHatasi, match="işaretsiz"):
        hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    assert yol.read_text(encoding="utf-8") == metin


def test_yari_bozuk_isaret_ve_gecersiz_ayar_hicbir_sey_yazmaz(tmp_path):
    yol = tmp_path / "bitki.yaml"
    bozuk = YAML_METNI + hazirlik_yaz.BASLANGIC + "\n"
    yol.write_text(bozuk, encoding="utf-8")
    with pytest.raises(YapilandirmaHatasi, match="işaretlerinden yalnızca biri"):
        hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    yol.write_text(YAML_METNI, encoding="utf-8")
    with pytest.raises(YapilandirmaHatasi, match="bilinmeyen"):
        hazirlik_yaz.hazirlik_yaz(yol, {"kaynak": "x"}, uygula=True)
    assert yol.read_text(encoding="utf-8") == YAML_METNI


def test_yazilan_dosya_yapilandirma_olarak_yuklenir(tmp_path):
    ham = ornek_ayar(tmp_path)
    yol = tmp_path / "gercek.yaml"
    yol.write_text("# yorum\n" + yaml.safe_dump(ham, allow_unicode=True), encoding="utf-8")
    hazirlik_yaz.hazirlik_yaz(yol, GECERLI, uygula=True)
    from src.config import yukle
    cfg = yukle(yol)
    assert cfg.hazirlik["class_prefix"] == "tomato__" and cfg.plant_id == "deneme"


# ------------------------------ prepare_dataset --config ------------------------------
def _yaml_yaz(tmp_path, hazirlik):
    yol = tmp_path / "bitki.yaml"
    yol.write_text(yaml.safe_dump(ornek_ayar(tmp_path, hazirlik=hazirlik), allow_unicode=True), encoding="utf-8")
    return yol


def _coz(monkeypatch, *arglar):
    monkeypatch.setattr(sys, "argv", ["prepare_dataset", *arglar])
    return pd_.ayarlari_coz(pd_.argumanlari_oku())


def test_config_degerleri_varsayilan_olur_komut_ustune_gecer(tmp_path, monkeypatch):
    yol = _yaml_yaz(tmp_path, GECERLI)
    r, kaynak = _coz(monkeypatch, "--config", str(yol), "--step", "export-split")
    assert r.plant == "deneme" and r.class_prefix == "tomato__" and r.suffix == "_v1"
    assert (r.dhash_threshold, r.phash_threshold, r.embedding_threshold) == (4, 8, 0.96)
    assert r.exclude_label_conflicts is True and kaynak["dhash"] == "YAML" and kaynak["min_edge"] == "varsayılan"

    r2, kaynak2 = _coz(monkeypatch, "--config", str(yol), "--step", "export-split", "--dhash-threshold", "6",
                       "--suffix", "_v2")
    assert r2.dhash_threshold == 6 and kaynak2["dhash"] == "komut"      # komut > YAML
    assert r2.phash_threshold == 8 and kaynak2["phash"] == "YAML"       # verilmeyen YAML'dan
    assert r2.suffix == "_v2"


def test_config_olmadan_eski_davranis(tmp_path, monkeypatch):
    r, kaynak = _coz(monkeypatch, "--plant", "bitki", "--step", "inventory")
    assert r.class_prefix == "" and r.min_edge == 0 and r.suffix == "" and r.exclude_class == []
    assert (r.dhash_threshold, r.phash_threshold) == (pd_.GEVSEK_DHASH, pd_.GEVSEK_PHASH)
    assert set(kaynak.values()) == {"varsayılan"}


def test_plant_ve_config_celisirse_ve_ikisi_de_yoksa_hata(tmp_path, monkeypatch):
    yol = _yaml_yaz(tmp_path, GECERLI)
    with pytest.raises(SystemExit, match="farklı"):
        _coz(monkeypatch, "--config", str(yol), "--plant", "baska")
    with pytest.raises(SystemExit, match="--plant veya --config"):
        _coz(monkeypatch, "--step", "inventory")


def test_external_adiminda_ek_ve_ana_ek_yamldan(tmp_path, monkeypatch):
    yol = _yaml_yaz(tmp_path, dict(GECERLI, external_suffix="_dis1"))
    r, _ = _coz(monkeypatch, "--config", str(yol), "--step", "export-external")
    assert r.suffix == "_dis1" and r.main_suffix == "_v1"


def test_ayar_ozeti_kaynaklari_gosterir_suslu_parantez_icermez(tmp_path, monkeypatch):
    yol = _yaml_yaz(tmp_path, GECERLI)
    r, kaynak = _coz(monkeypatch, "--config", str(yol), "--step", "export-split", "--embedding-threshold", "0.9")
    ozet = pd_.ayar_ozeti(r, kaynak)
    assert "embedding=0.9 (komut)" in ozet and "dhash=4 (YAML)" in ozet and "{" not in ozet and "}" not in ozet
