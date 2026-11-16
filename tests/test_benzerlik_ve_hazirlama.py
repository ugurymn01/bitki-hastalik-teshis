"""Yakın görüntü (sızıntı) kontrolü, hazır görüntü eşleşmesi, yol çözümleme ve güven aralıkları."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import ornek_ayar, sentetik_tablo
from src import benzerlik, evaluation
from src.config import PROJE_KOKU, SinifBilgisi, sinif_bilgisi_yukle, yapilandirma_olustur
from src.datasets import etiketleri_coz, veri_dogrula, yolu_coz
from src.hatalar import VeriGuvenligiHatasi
from src.preprocessing import goruntuleri_hazirla, hazir_dosya_adi, hazir_ornek_dogrula


def gurultu(yol: Path, tohum: int, boyut: int = 64, parlaklik: int = 0) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    dizi = np.random.default_rng(tohum).integers(0, 200, (boyut, boyut, 3), dtype=np.uint8)
    Image.fromarray(np.clip(dizi.astype(int) + parlaklik, 0, 255).astype(np.uint8)).save(yol)
    return yol


def tablo_olustur(tmp_path, bolumler: dict) -> pd.DataFrame:
    """bolumler: {bolum: [(dosya_adi, tohum), ...]} — aynı tohum = aynı görüntü."""
    satirlar = []
    for bolum, dosyalar in bolumler.items():
        for ad, tohum in dosyalar:
            satirlar.append({"dosya_yolu": str(gurultu(tmp_path / bolum / ad, tohum)), "bolum": bolum})
    return pd.DataFrame(satirlar)


# ---------------------------- hash ----------------------------
def test_bolumler_arasi_ayni_goruntu_bulunur_ayni_bolumdekiler_sayilmaz(tmp_path):
    tablo = tablo_olustur(tmp_path, {"egitim": [("a.png", 1), ("b.png", 2), ("b_kopya.png", 2)],
                                     "test": [("a_kopya.png", 1), ("c.png", 3)]})
    ciftler = benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum")
    assert len(ciftler) == 1  # yalnızca egitim/a <-> test/a_kopya; egitim içindeki b kopyası sayılmaz
    assert {Path(ciftler.loc[0, "dosya_a"]).name, Path(ciftler.loc[0, "dosya_b"]).name} == {"a.png", "a_kopya.png"}
    assert ciftler.loc[0, "dhash_uzakligi"] == 0 and ciftler.loc[0, "yontem"] == "hash"


def test_parlakligi_degismis_kopya_da_yakalanir(tmp_path):
    tablo = pd.DataFrame([
        {"dosya_yolu": str(gurultu(tmp_path / "e.png", 5)), "bolum": "egitim"},
        {"dosya_yolu": str(gurultu(tmp_path / "t.png", 5, parlaklik=25)), "bolum": "test"},
        {"dosya_yolu": str(gurultu(tmp_path / "x.png", 6)), "bolum": "test"}])
    assert len(benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum")) == 1


def test_farkli_goruntuler_yakin_sayilmaz(tmp_path):
    tablo = tablo_olustur(tmp_path, {"egitim": [("a.png", 1), ("b.png", 2)], "test": [("c.png", 3), ("d.png", 4)]})
    assert benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum").empty


def test_gomme_esigi_hash_kacirsa_da_yakalar(tmp_path, monkeypatch):
    tablo = tablo_olustur(tmp_path, {"egitim": [("a.png", 1), ("b.png", 2)], "test": [("c.png", 3)]})
    vektorler = np.array([[1, 0, 0], [0, 1, 0], [0.99, 0.0, 0.141]], dtype=np.float32)
    vektorler /= np.linalg.norm(vektorler, axis=1, keepdims=True)  # a ile c: kosinüs ~0.99
    monkeypatch.setattr(benzerlik, "gommeleri_hesapla", lambda yollar: vektorler)
    ciftler = benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum", None, None, 8, 12, 0.92)
    assert len(ciftler) == 1 and ciftler.loc[0, "yontem"] == "gomme" and ciftler.loc[0, "kosinus"] > 0.98
    assert benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum", None, None, 8, 12, None).empty


def test_gomme_kullanilamazsa_hash_ile_devam_edilir(tmp_path, monkeypatch):
    def hata(_):
        raise benzerlik.GommeKullanilamiyor("ağırlık yok")
    monkeypatch.setattr(benzerlik, "gommeleri_hesapla", hata)
    tablo = tablo_olustur(tmp_path, {"egitim": [("a.png", 1)], "test": [("a2.png", 1)]})
    mesajlar = []
    ciftler = benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum", None, None, 8, 12, 0.92,
                                                      uyari=mesajlar.append)
    assert len(ciftler) == 1 and mesajlar and "ağırlık yok" in mesajlar[0]


def test_unicode_yolda_hash_hesaplanir(tmp_path):
    yol = gurultu(tmp_path / "çiçek yaprağı ğüşıöç" / "görüntü.png", 1)
    assert isinstance(benzerlik.dhash_ve_phash(yol)[0], int)


# ---------------------------- veri_dogrula politikaları ----------------------------
@pytest.mark.parametrize("politika,hata_beklenir,uyari_beklenir", [
    ("error", True, False), ("warn", False, True), ("off", False, False)])
def test_yakin_komsu_politikasi(tmp_path, politika, hata_beklenir, uyari_beklenir):
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path, near_duplicate_policy=politika))
    tablo = sentetik_tablo(tmp_path)  # aynı sınıfın görüntüleri bölümler arasında birebir aynı renk -> yakın
    tablo = etiketleri_coz(tablo, cfg, sinif_bilgisi_yukle(cfg))
    sonuc = veri_dogrula(tablo, cfg, 3)
    assert any("yakın komşu" in h for h in sonuc.hatalar) == hata_beklenir
    assert any("yakın komşu" in u for u in sonuc.uyarilar) == uyari_beklenir
    assert (len(sonuc.yakin_ciftler) > 0) == (politika != "off")


def test_yakin_komsu_ozeti_test_goruntusu_sayar(tmp_path):
    tablo = tablo_olustur(tmp_path, {"egitim": [("a.png", 1)], "test": [("a2.png", 1), ("c.png", 3)]})
    c = benzerlik.bolumler_arasi_yakin_ciftler(tablo, "dosya_yolu", "bolum")
    o = benzerlik.yakin_cift_ozeti(c, len(tablo), "test")
    assert o["yakin_cift_sayisi"] == 1 and o["test_goruntusu_etkilenen"] == 1 and o["etkilenen_goruntu_sayisi"] == 2


# ---------------------------- hazır görüntü eşleşmesi ----------------------------
def _hazirlik_cfg(tmp_path):
    return yapilandirma_olustur(ornek_ayar(tmp_path, preprocessing={"crop_leaf": False, "pad_to_square": False}))


def test_hazir_dosya_adi_satir_sirasindan_bagimsiz(tmp_path):
    tablo = sentetik_tablo(tmp_path)
    cfg = _hazirlik_cfg(tmp_path)
    log = lambda *_: None  # noqa: E731
    ilk = goruntuleri_hazirla(tablo, cfg, log=log)
    # Aynı görüntüler FARKLI satır sırasıyla ve farklı alt kümeyle: eşleşme yine doğru olmalı
    karisik = tablo.sample(frac=1.0, random_state=3).reset_index(drop=True)
    ikinci = goruntuleri_hazirla(karisik, cfg, log=log)
    ad = dict(zip(ilk["dosya_yolu"], ilk["hazir_dosya_yolu"]))
    assert all(ad[r.dosya_yolu] == r.hazir_dosya_yolu for r in ikinci.itertuples())
    assert hazir_ornek_dogrula(ikinci, cfg, n=len(ikinci)) == len(ikinci)
    assert hazir_dosya_adi("x", tablo.dosya_yolu[0]) == hazir_dosya_adi("x", tablo.dosya_yolu[0])
    assert hazir_dosya_adi("x", tablo.dosya_yolu[0]) != hazir_dosya_adi("x", tablo.dosya_yolu[1])


def test_bayat_veya_yanlis_hazir_goruntu_yakalanir(tmp_path):
    tablo = pd.DataFrame([{"dosya_yolu": str(gurultu(tmp_path / f"h{i}.png", 10 + i, 48)), "sinif_indeksi": 0,
                           "benzerlik_grubu": i, "bolum": "egitim"} for i in range(4)])
    cfg = _hazirlik_cfg(tmp_path)
    hazir = goruntuleri_hazirla(tablo, cfg, log=lambda *_: None)
    # Bir hazır dosyayı BAŞKA bir görüntünün hazır haliyle değiştir (eski satır-sırası hatası senaryosu)
    kaynak, hedef = hazir.hazir_dosya_yolu[1], hazir.hazir_dosya_yolu[0]
    Path(hedef).write_bytes(Path(kaynak).read_bytes())
    with pytest.raises(VeriGuvenligiHatasi, match="uyuşmuyor"):
        hazir_ornek_dogrula(hazir, cfg, n=4)


def test_farkli_onisleme_ayariyla_uretilmis_klasor_durdurur(tmp_path):
    tablo = sentetik_tablo(tmp_path)
    cfg = _hazirlik_cfg(tmp_path)
    goruntuleri_hazirla(tablo, cfg, log=lambda *_: None)
    baska = yapilandirma_olustur({**cfg.sozluk(), "preprocessing": {"crop_leaf": False, "pad_to_square": True}})
    with pytest.raises(VeriGuvenligiHatasi, match="farklı ön işleme"):
        goruntuleri_hazirla(tablo, baska, log=lambda *_: None)


# ---------------------------- yol çözümleme ----------------------------
def test_yolu_coz(tmp_path):
    assert yolu_coz("veri/ham/x.png") == str(PROJE_KOKU / "veri" / "ham" / "x.png")  # göreli -> proje kökü
    var = tmp_path / "var.png"
    var.write_bytes(b"x")
    assert yolu_coz(str(var)) == str(var)  # var olan mutlak yol aynen
    assert yolu_coz("") == "" and yolu_coz("nan") == "nan"
    # Taşınmış proje: eski makinedeki mutlak yol, 'veri' klasöründen itibaren bu projeye bağlanır
    gercek = next((PROJE_KOKU / "veri" / "islenmis" / "kahve").glob("kahve_sinif_bilgileri.json"), None)
    if gercek is not None:
        eski = r"D:\baska_makine\proje\veri\islenmis\kahve\kahve_sinif_bilgileri.json"
        assert Path(yolu_coz(eski)) == gercek


# ---------------------------- güven aralıkları ve sınıf bazlı sonuçlar ----------------------------
def test_wilson_araligi():
    assert evaluation.wilson_araligi(0, 10)[0] == 0.0
    assert evaluation.wilson_araligi(10, 10)[1] == 1.0
    assert np.isnan(evaluation.wilson_araligi(0, 0)[0])
    alt, ust = evaluation.wilson_araligi(83, 88)  # narenciye v1: %94,3
    assert alt == pytest.approx(0.874, abs=0.002) and ust == pytest.approx(0.975, abs=0.002)
    k_alt, k_ust = evaluation.wilson_araligi(830, 880)  # örneklem büyüdükçe aralık daralır
    assert (k_ust - k_alt) < (ust - alt)
    assert evaluation.wilson_araligi(9, 9)[0] == pytest.approx(0.70, abs=0.01)  # 9/9 bile %100 kesinlik değil


def test_esik_guvenilirlik_notu():
    assert "küçük" in evaluation.esik_guvenilirlik_notu(86)
    assert evaluation.esik_guvenilirlik_notu(1000) is None


def test_sinif_bazli_sonuclar_zayif_destegi_isaretler():
    siniflar = SinifBilgisi(["a", "b"], ["A", "B"])
    df = pd.DataFrame({"gercek_sinif_indeksi": [0] * 30 + [1] * 5,
                       "tahmin_sinif_indeksi": [0] * 28 + [1] * 2 + [1] * 5})
    s = evaluation.sinif_bazli_sonuclar(df, siniflar)
    assert s.loc[0, "destek"] == 30 and s.loc[0, "dogru"] == 28 and s.loc[0, "uyari"] == ""
    assert s.loc[1, "destek"] == 5 and "zayıf" in s.loc[1, "uyari"]
    assert s.loc[1, "recall_alt_sinir95"] < s.loc[1, "duyarlilik_recall"] == 1.0


def test_esik_tablosu_alt_sinir_icerir():
    df = pd.DataFrame({"dogru_tahmin": [True] * 9 + [False], "guven": [0.9] * 10})
    t = evaluation.esik_tablosu(df, [0.5])
    assert t.loc[0, "otomatik_dogruluk_alt_sinir95"] < t.loc[0, "otomatik_sonuc_dogrulugu"]
