"""Kısayol testi: çekim koşulundan (parlaklık/renk, ay) sınıf tahmin edilebiliyor mu?"""
import json

import numpy as np
import pytest
from PIL import Image

from src import kisayol


def resim(yol, tohum, ortalama, boyut=64, std=25):
    rng = np.random.default_rng(tohum)
    dizi = np.clip(rng.normal(ortalama, std, (boyut, boyut, 3)), 0, 255).astype(np.uint8)
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(dizi).save(yol)
    return str(yol)


def veri(tmp_path, ortalamalar: dict, adet=30):
    yollar, etiketler = [], []
    tohum = 0
    for sinif, ort in ortalamalar.items():
        for i in range(adet):
            tohum += 1
            yollar.append(resim(tmp_path / sinif / f"{i}.png", tohum, ort))
            etiketler.append(sinif)
    return yollar, etiketler


def test_farkli_parlaklikli_siniflar_yuksek_risk(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60, "b": 150})
    s = kisayol.kisayol_testi(yollar, etiketler, exif=False)
    assert s["genel"]["dengeli_dogruluk"] > 0.95 and s["genel"]["risk"] == "yüksek"
    assert s["yuksek_riskli_cift_sayisi"] == 1
    assert "Kısayol riski: yüksek" in s["yorum"][0]


def test_ayni_dagilimli_siniflar_dusuk_risk(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 100, "b": 100, "c": 100}, adet=40)
    s = kisayol.kisayol_testi(yollar, etiketler, exif=False)
    assert s["genel"]["risk"] == "düşük" and s["genel"]["dengeli_dogruluk"] < s["genel"]["sans_duzeyi"] + 0.15
    assert s["yuksek_riskli_cift_sayisi"] == 0


def test_grup_duyarli_cv_ayni_grubu_bolmez(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60, "b": 150}, adet=20)
    gruplar = [i // 4 for i in range(len(yollar))]  # 4'lü gruplar, her grup tek sınıf
    s = kisayol.kisayol_testi(yollar, etiketler, gruplar, exif=False)
    assert s["genel"]["grup_duyarli"] is True and s["genel"]["dengeli_dogruluk"] > 0.9


def test_cok_kucuk_sinif_testten_cikarilir_ve_uyarilir(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60, "b": 150}, adet=20)
    yollar.append(resim(tmp_path / "nadir" / "0.png", 999, 100))
    etiketler.append("nadir")
    s = kisayol.kisayol_testi(yollar, etiketler, exif=False)
    assert s["genel"]["sinif_sayisi"] == 2 and any("nadir" in u for u in s["uyarilar"])


def test_tek_sinif_hata_verir(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60}, adet=10)
    with pytest.raises(ValueError, match="en az 2 sınıf"):
        kisayol.kisayol_testi(yollar, etiketler, exif=False)


def test_oturum_analizi_exif_yoksa_acik_not(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60, "b": 150})
    s = kisayol.kisayol_testi(yollar, etiketler)  # PNG'lerde EXIF yok
    assert "EXIF çekim tarihi yok" in s["oturum_analizi"]["not"]


def test_oturum_analizi_ayrik_aylari_ve_eksik_metadatayi_bulur(tmp_path, monkeypatch):
    yollar, etiketler = veri(tmp_path, {"a": 100, "b": 100, "c": 100}, adet=12)
    def sahte(yol):
        sinif = str(yol).replace("\\", "/").split("/")[-2]
        return {"a": ("2022-03-05", "iPhone"), "b": ("2022-08-10", "iPhone"), "c": ("2022-08-11", None)}[sinif]
    monkeypatch.setattr(kisayol, "exif_bilgisi", sahte)
    o = kisayol.kisayol_testi(yollar, etiketler)["oturum_analizi"]
    assert {(c["sinif_a"], c["sinif_b"]) for c in o["ayrik_donemli_ciftler"]} == {("a", "b"), ("a", "c")}
    assert o["metadata_eksik_oran_sinif_bazli"]["c"] == 1.0 and o["metadata_eksikligi_sinifa_bagli"] is True


def test_rapor_yaz_json_ve_csv(tmp_path):
    yollar, etiketler = veri(tmp_path, {"a": 60, "b": 150}, adet=12)
    s = kisayol.kisayol_testi(yollar, etiketler, exif=False)
    json_yolu, csv_yolu = kisayol.rapor_yaz(s, tmp_path / "rapor", "13")
    d = json.loads(json_yolu.read_text(encoding="utf-8"))
    assert d["genel"]["risk"] == "yüksek" and "_cift_tablosu" not in d and csv_yolu.exists()
    mesajlar = []
    kisayol.ozeti_yazdir(d, mesajlar.append)
    assert "RİSK: YÜKSEK" in mesajlar[0]


def test_exif_bilgisi_okur(tmp_path):
    yol = tmp_path / "e.jpg"
    g = Image.new("RGB", (32, 32), (100, 100, 100))
    ex = g.getexif()
    ex[306] = "2022:03:05 10:00:00"
    ex[272] = "iPhone 13 Pro Max"
    g.save(yol, exif=ex)
    assert kisayol.exif_bilgisi(yol) == ("2022-03-05", "iPhone 13 Pro Max")
    assert kisayol.exif_bilgisi(tmp_path / "yok.jpg") == (None, None)


def merkez_resim(yol, tohum, merkez_ortalama, boyut=64):
    """Arka plan (kenar) her sınıfta aynı dağılımda; yalnızca merkez ('yaprak') sınıfa göre değişir."""
    rng = np.random.default_rng(tohum)
    dizi = np.clip(rng.normal(100, 25, (boyut, boyut, 3)), 0, 255)
    a, b = boyut // 4, 3 * boyut // 4
    dizi[a:b, a:b] = np.clip(rng.normal(merkez_ortalama, 25, (b - a, b - a, 3)), 0, 255)
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(dizi.astype(np.uint8)).save(yol)
    return str(yol)


def test_yaprak_farki_meşru_sinyaldir_kenar_riski_dusuk_kalir(tmp_path):
    yollar, etiketler, tohum = [], [], 0
    for sinif, ort in {"saglikli": 60, "hasta": 170}.items():
        for i in range(30):
            tohum += 1
            yollar.append(merkez_resim(tmp_path / sinif / f"{i}.png", tohum, ort))
            etiketler.append(sinif)
    s = kisayol.kisayol_testi(yollar, etiketler, exif=False)["genel"]
    assert s["tum_goruntu"]["dengeli_dogruluk"] > 0.9          # yaprak içeriği ayırıyor (meşru sinyal)
    assert s["kenar"]["dengeli_dogruluk"] < 0.75               # arka plan ayırmıyor -> kısayol yok
    assert s["risk"] == "düşük"
