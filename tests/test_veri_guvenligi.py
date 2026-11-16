import pandas as pd
import pytest

from conftest import sentetik_tablo
from src.config import sinif_bilgisi_yukle
from src.datasets import (ETIKET_SUTUNU, bolum_tablosunu_yukle, etiket_araligini_kontrol_et, etiketleri_coz,
                          grup_sizintisi_bul, veri_dogrula)
from src.hatalar import VeriGuvenligiHatasi


def _hazir(cfg, tablo):
    return etiketleri_coz(tablo, cfg, sinif_bilgisi_yukle(cfg))


def test_temiz_tablo_gecer(cfg, tmp_path):
    sonuc = veri_dogrula(_hazir(cfg, sentetik_tablo(tmp_path)), cfg, 3)
    assert sonuc.hatalar == []
    sonuc.kontrol_et()


def test_grup_sizintisi_tespit_edilir_ve_egitimi_durdurur(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    # Eğitimdeki bir grubu teste de koy
    tablo.loc[tablo.index[-1], "benzerlik_grubu"] = tablo.loc[0, "benzerlik_grubu"]
    sizinti = grup_sizintisi_bul(tablo, "benzerlik_grubu", "bolum")
    assert len(sizinti) == 1 and sizinti.loc[0, "bolum_sayisi"] == 2
    sonuc = veri_dogrula(_hazir(cfg, tablo), cfg, 3)
    assert any("sızıntı" in h for h in sonuc.hatalar)
    with pytest.raises(VeriGuvenligiHatasi, match="sızıntı"):
        sonuc.kontrol_et()


def test_ayni_dosya_yolu_iki_bolumde_sizinti_sayilir(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    tablo.loc[tablo.index[-1], "dosya_yolu"] = tablo.loc[0, "dosya_yolu"]
    sonuc = veri_dogrula(_hazir(cfg, tablo), cfg, 3)
    assert any("dosya yolu" in h for h in sonuc.hatalar)


def test_etiket_araligi_disinda_deger_reddedilir(cfg, tmp_path):
    with pytest.raises(VeriGuvenligiHatasi, match="0-2"):
        etiket_araligini_kontrol_et(pd.Series([0, 1, 3]), 3)
    with pytest.raises(VeriGuvenligiHatasi):
        etiket_araligini_kontrol_et(pd.Series([-1, 0, 1]), 3)
    etiket_araligini_kontrol_et(pd.Series([0, 1, 2]), 3)

    tablo = sentetik_tablo(tmp_path)
    tablo.loc[0, "sinif_indeksi"] = 7
    with pytest.raises(VeriGuvenligiHatasi):
        _hazir(cfg, tablo)


def test_sinif_adi_etiketleri_indekse_cevrilir(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    tablo["sinif_indeksi"] = tablo["sinif_indeksi"].map({0: "a", 1: "b", 2: "c"})
    assert _hazir(cfg, tablo)[ETIKET_SUTUNU].tolist() == sentetik_tablo(tmp_path)["sinif_indeksi"].tolist()
    tablo.loc[0, "sinif_indeksi"] = "bilinmeyen"
    with pytest.raises(VeriGuvenligiHatasi, match="Tanımsız"):
        _hazir(cfg, tablo)


def test_bos_bolum_yakalanir(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    tablo = tablo[tablo["bolum"] != "test"]
    sonuc = veri_dogrula(_hazir(cfg, tablo), cfg, 3)
    assert any("'test' bölümü boş" in h for h in sonuc.hatalar)


def test_eksik_dosya_ve_bozuk_yol(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path, resim_yaz=False)
    sonuc = veri_dogrula(_hazir(cfg, tablo), cfg, 3)
    assert any("bulunamadı" in h for h in sonuc.hatalar)
    tablo2 = sentetik_tablo(tmp_path)
    tablo2.loc[0, "dosya_yolu"] = ""
    assert any("boş/bozuk yol" in h for h in veri_dogrula(_hazir(cfg, tablo2), cfg, 3).hatalar)


def test_beklenmeyen_bolum_adi_ve_eksik_sutun(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    tablo.loc[0, "bolum"] = "val"
    assert any("Beklenmeyen bölüm" in h for h in veri_dogrula(_hazir(cfg, tablo), cfg, 3).hatalar)
    assert any("eksik sütunlar" in h for h in
               veri_dogrula(tablo.drop(columns=["benzerlik_grubu"]), cfg, 3).hatalar)


def test_bolum_csv_parcalari_birlestirilir_ve_mevcut_dosya_ezilmez(tmp_path):
    from conftest import ornek_ayar
    from src.config import yapilandirma_olustur
    tablo = sentetik_tablo(tmp_path)
    parcalar = {}
    for bolum in ("egitim", "dogrulama", "test"):
        yol = tmp_path / f"{bolum}.csv"
        tablo[tablo["bolum"] == bolum].drop(columns=["bolum"]).to_csv(yol, index=False)
        parcalar[bolum] = str(yol)
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path, split_csv_parts=parcalar))
    birlesik = bolum_tablosunu_yukle(cfg, log=lambda *_: None)
    assert len(birlesik) == len(tablo) and set(birlesik["bolum"]) == {"egitim", "dogrulama", "test"}
    yol = cfg.mutlak(cfg.split_csv)
    assert yol.exists()
    yol.write_text("elle,yazildi\n1,2\n", encoding="utf-8")  # mevcut dosya korunmalı
    assert list(bolum_tablosunu_yukle(cfg, log=lambda *_: None).columns) == ["elle", "yazildi"]
