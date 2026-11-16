"""prepare_dataset.py: gruplama, bölme dışa aktarma, etiket çelişkisi, dev grup koruması, dış doğrulama."""
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import prepare_dataset as pd_


def gurultu(yol: Path, tohum: int, boyut=(256, 256), uzanti_formati="PNG") -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    dizi = np.random.default_rng(tohum).integers(0, 200, (boyut[1], boyut[0], 3), dtype=np.uint8)
    Image.fromarray(dizi).save(yol, format=uzanti_formati)
    return yol


@pytest.fixture
def ortam(tmp_path, monkeypatch):
    """tmp_path'i geçici 'proje kökü' yapar: veri/ham/bitki/{A,B,C} (sınıf başına 14 farklı görüntü)."""
    monkeypatch.setattr(pd_, "PROJE_KOKU", tmp_path)
    monkeypatch.setitem(pd_.ESIKLER, "embedding", 0.0)  # birim testlerde ImageNet ağırlığı gerekmez
    kaynak = tmp_path / "veri" / "ham" / "bitki"
    tohum = 0
    for sinif in "ABC":
        for i in range(14):
            tohum += 1
            gurultu(kaynak / sinif / f"{sinif}_{i}.png", tohum)
    bilgi = {"sinif_listesi": ["a", "b", "c"], "sinif_indeksleri": {"a": 0, "b": 1, "c": 2},
             "turkce_sinif_adlari": {"a": "A sınıfı", "b": "B sınıfı", "c": "C sınıfı"}}
    hedef = tmp_path / "veri" / "islenmis" / "bitki"
    hedef.mkdir(parents=True)
    (hedef / "bitki_sinif_bilgileri.json").write_text(json.dumps(bilgi), encoding="utf-8")
    return tmp_path, kaynak


def csv_oku(yol: Path) -> list[dict]:
    with open(yol, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_gruplari_bol_grup_butunlugu_ve_oranlar():
    gruplar = {"x": [{"grup": f"g{i}", "kayitlar": [{"id": i}]} for i in range(40)]}
    gruplar["x"].append({"grup": "buyuk", "kayitlar": [{"id": 100 + k} for k in range(3)]})
    atama = pd_._gruplari_bol(gruplar)
    assert set(atama) == {g["grup"] for g in gruplar["x"]}  # her grup tek bir bölüme atanır
    sayac = Counter()
    for g in gruplar["x"]:
        sayac[atama[g["grup"]]] += len(g["kayitlar"])
    toplam = sum(sayac.values())
    assert sayac["egitim"] / toplam == pytest.approx(0.70, abs=0.06)
    assert sayac["dogrulama"] > 0 and sayac["test"] > 0


def test_export_split_goreli_yol_grup_butunlugu_bagimsiz_kontrol(ortam):
    kok, kaynak = ortam
    # A sınıfına birebir kopya ekle: aynı grupta ve aynı bölümde olmalı
    shutil.copy(kaynak / "A" / "A_0.png", kaynak / "A" / "A_0_kopya.png")
    sonuc = pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), False, "_v2")
    satirlar = csv_oku(kok / "veri" / "islenmis" / "bitki" / "bitki_grup_tabanli_bolumler_v2.csv")
    assert len(satirlar) == 43 and sonuc["toplam_satir_sayisi"] == 43
    assert all(not Path(s["dosya_yolu"]).is_absolute() and "\\" not in s["dosya_yolu"] for s in satirlar)
    assert all((kok / s["dosya_yolu"]).exists() for s in satirlar)  # göreli yollar proje köküne göre çözülür
    bolum = {s["dosya_yolu"].split("/")[-1]: (s["benzerlik_grubu"], s["yeni_veri_bolumu"]) for s in satirlar}
    assert bolum["A_0.png"] == bolum["A_0_kopya.png"]
    grup_bolumleri = {}
    for s in satirlar:
        grup_bolumleri.setdefault(s["benzerlik_grubu"], set()).add(s["yeni_veri_bolumu"])
    assert all(len(b) == 1 for b in grup_bolumleri.values())  # hiçbir grup birden fazla bölüme dağılmaz
    assert sonuc["bagimsiz_sizinti_kontrolu"]["bolme_esigi"]["ayni_sinifli_yakin_cift"] == 0
    assert sorted({s["yeni_veri_bolumu"] for s in satirlar}) == ["dogrulama", "egitim", "test"]


def test_export_mevcut_csvnin_ustune_yazmaz_dry_run_yazmaz(ortam):
    kok, kaynak = ortam
    hedef = kok / "veri" / "islenmis" / "bitki" / "bitki_grup_tabanli_bolumler.csv"
    pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), True)
    assert not hedef.exists()  # dry-run
    pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), False)
    icerik = hedef.read_bytes()
    with pytest.raises(FileExistsError, match="--suffix"):
        pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), False)
    assert hedef.read_bytes() == icerik
    pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), False, "_v2")  # yeni ad serbest
    assert (hedef.parent / "bitki_grup_tabanli_bolumler_v2.csv").exists()


def test_etiket_celiskisi_secenekle_cikarilir(ortam):
    kok, kaynak = ortam
    shutil.copy(kaynak / "A" / "A_1.png", kaynak / "B" / "capraz.png")  # aynı görüntü iki sınıfta
    varsayilan = pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), True)
    assert varsayilan["toplam_satir_sayisi"] == 43
    assert varsayilan["farkli_sinif_etiketli_yakin_cift_sayisi"] >= 1
    cikarilmis = pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), True, "", celismeleri_cikar=True)
    assert cikarilmis["toplam_satir_sayisi"] == 41  # çelişen iki görüntü de çıkarıldı
    assert cikarilmis["etiket_celiskisi_nedeniyle_cikarilan_goruntu_sayisi"] == 2
    assert any("A_1.png" in d for d in cikarilmis["etiket_celiskisi_nedeniyle_cikarilanlar"])
    assert cikarilmis["bagimsiz_sizinti_kontrolu"]["bolme_esigi"]["farkli_sinifli_yakin_cift"] == 0


def test_dev_benzerlik_grubu_reddedilir(ortam):
    kok, kaynak = ortam
    for i in range(12):  # A sınıfında 12 özdeş görüntü -> tek dev grup
        shutil.copy(kaynak / "A" / "A_0.png", kaynak / "A" / f"ozdes_{i}.png")
    with pytest.raises(ValueError, match="dev bir benzerlik grubu"):
        pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), True)


@pytest.fixture
def suzgec_temiz(monkeypatch):
    """Her testte süzgeç varsayılan (kısıtsız) halden başlar ve test sonunda geri döner."""
    monkeypatch.setitem(pd_.SURUZGEC, "uzantilar", None)
    monkeypatch.setitem(pd_.SURUZGEC, "tam_boyut", None)
    monkeypatch.setitem(pd_.SURUZGEC, "en_kucuk_kenar", 0)


def _karisik_veri(kaynak):
    gurultu(kaynak / "A" / "jpg_olan.jpg", 900, boyut=(300, 200), uzanti_formati="JPEG")
    gurultu(kaynak / "A" / "kucuk.png", 901, boyut=(128, 128))


def test_varsayilan_suzgec_yok_her_goruntu_kabul_edilir(ortam, suzgec_temiz):
    kok, kaynak = ortam
    _karisik_veri(kaynak)
    adlar = {k["dosya_yolu"].name for k in pd_._uyumlu_alt_kume(kaynak, set())}
    assert {"jpg_olan.jpg", "kucuk.png"} <= adlar and len(adlar) == 44
    assert pd_.suzgec_aktif_mi() is False
    assert pd_.suzgec_ozeti() == {"uzantilar": "hepsi", "tam_boyut": "kısıt yok", "en_kucuk_kenar": "kısıt yok"}


def test_suzgec_dosya_turu_tam_boyut_ve_en_kucuk_kenar(ortam, suzgec_temiz, monkeypatch):
    kok, kaynak = ortam
    _karisik_veri(kaynak)
    monkeypatch.setitem(pd_.SURUZGEC, "uzantilar", {".png"})
    monkeypatch.setitem(pd_.SURUZGEC, "tam_boyut", (256, 256))
    adlar = {k["dosya_yolu"].name for k in pd_._uyumlu_alt_kume(kaynak, {"C"})}
    assert "jpg_olan.jpg" not in adlar and "kucuk.png" not in adlar and len(adlar) == 28  # eski narenciye davranışı
    monkeypatch.setitem(pd_.SURUZGEC, "tam_boyut", None)
    monkeypatch.setitem(pd_.SURUZGEC, "uzantilar", None)
    monkeypatch.setitem(pd_.SURUZGEC, "en_kucuk_kenar", 200)
    adlar = {k["dosya_yolu"].name for k in pd_._uyumlu_alt_kume(kaynak, set())}
    assert "kucuk.png" not in adlar and "jpg_olan.jpg" in adlar  # 200x300 jpg'nin kısa kenarı 200: kalır
    assert pd_.suzgec_ozeti()["en_kucuk_kenar"] == 200


def test_secim_kriterleri_raporlara_yazilir(ortam, suzgec_temiz, monkeypatch):
    kok, kaynak = ortam
    monkeypatch.setitem(pd_.SURUZGEC, "uzantilar", {".png"})
    sonuc = pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), True)
    assert sonuc["secim_kriterleri"]["uzantilar"] == [".png"] and sonuc["secim_kriterleri"]["tam_boyut"] == "kısıt yok"


def test_komut_satiri_secenekleri_suzgeci_ayarlar(ortam, suzgec_temiz, monkeypatch, capsys):
    kok, kaynak = ortam
    gurultu(kaynak / "A" / "jpg_olan.jpg", 900, boyut=(300, 200), uzanti_formati="JPEG")
    monkeypatch.setattr("sys.argv", ["prepare_dataset", "--plant", "bitki", "--source", "veri/ham/bitki",
                                      "--step", "inventory", "--dry-run", "--extensions", "png", ".JPG",
                                      "--exact-size", "256x256", "--min-edge", "100"])
    pd_.main()
    assert pd_.SURUZGEC["uzantilar"] == {".png", ".jpg"} and pd_.SURUZGEC["tam_boyut"] == (256, 256)
    assert pd_.SURUZGEC["en_kucuk_kenar"] == 100
    monkeypatch.setattr("sys.argv", ["prepare_dataset", "--plant", "bitki", "--source", "veri/ham/bitki",
                                      "--step", "inventory", "--dry-run", "--exact-size", "bozuk"])
    with pytest.raises(SystemExit, match="GENxYUK"):
        pd_.main()


def test_dis_dogrulama_ana_bolmede_olmayanlari_alir(ortam):
    kok, kaynak = ortam
    pd_.bolunmeyi_disa_aktar("bitki", kaynak, set(), False)
    gurultu(kaynak / "A" / "dis_1.jpg", 700, boyut=(300, 200), uzanti_formati="JPEG")      # farklı biçim
    shutil.copy(kaynak / "B" / "B_3.png", kaynak / "B" / "ana_kopyasi.png")                # ana bölmeyle birebir aynı
    gurultu(kaynak / "Z" / "z.png", 701)                                                  # modelde olmayan sınıf
    sonuc = pd_.dis_dogrulama_disa_aktar("bitki", kaynak, set(), False)
    satirlar = csv_oku(kok / "veri" / "islenmis" / "bitki" / "bitki_dis_dogrulama.csv")
    assert [Path(s["dosya_yolu"]).name for s in satirlar] == ["dis_1.jpg"]
    assert satirlar[0]["sinif"] == "a" and satirlar[0]["sinif_indeksi"] == "0"
    assert sonuc["atlananlar"]["ana_bolmeyle_birebir_ayni"] == 1
    assert any(k.startswith("sinif_modelde_yok") for k in sonuc["atlananlar"])
    assert any("dengesiz" in u for u in sonuc["uyarilar"]) and any("hiç örneği olmayan" in u for u in sonuc["uyarilar"])
    with pytest.raises(FileExistsError):
        pd_.dis_dogrulama_disa_aktar("bitki", kaynak, set(), False)


def test_benzerlik_gruplama_yalniz_ayni_sinifi_birlestirir(ortam):
    kok, kaynak = ortam
    shutil.copy(kaynak / "A" / "A_2.png", kaynak / "A" / "A_2_kopya.png")   # aynı sınıf -> grup
    shutil.copy(kaynak / "A" / "A_3.png", kaynak / "B" / "A_3_capraz.png")  # farklı sınıf -> grup DEĞİL
    sonuc = pd_.benzer_goruntuleri_bul("bitki", kaynak)
    assert sonuc["benzerlik_grubu_sayisi"] == 1
    assert sonuc["farkli_sinif_etiketli_benzerlik_grubu_sayisi"] == 0
    assert sonuc["farkli_sinif_etiketli_yakin_cift_sayisi"] == 1


def test_class_prefix_yalniz_secilen_bitkinin_siniflarini_okur(ortam, monkeypatch):
    kok, kaynak = ortam
    # Aynı ham klasörde ikinci bir bitki (ön ek: y__) -> seçilmemeli
    for i in range(5):
        gurultu(kaynak / "y__K" / f"k_{i}.png", 800 + i)
    monkeypatch.setitem(pd_.SINIF_ONEKI, "deger", "")
    assert len(pd_._sinif_klasorleri(kaynak)) == 4
    # Gerçek senaryo: tüm klasörler 'x__' önekli, tek bitki seçilir
    for sinif in "ABC":
        (kaynak / sinif).rename(kaynak / f"x__{sinif}")
    monkeypatch.setitem(pd_.SINIF_ONEKI, "deger", "x__")
    assert [k.name for k in pd_._sinif_klasorleri(kaynak)] == ["x__A", "x__B", "x__C"]
    assert len(pd_.kaynak_goruntuleri(kaynak)) == 42
    assert pd_._sinif_kimligi("x__N_K") == "n_k" and pd_._sinif_kimligi("x__A") == "a"
    envanter = pd_.envanter_olustur("bitki", kaynak)
    assert envanter["sinif_sayisi"] == 3 and envanter["toplam_goruntu_sayisi"] == 42


def test_class_prefix_bos_ise_eski_davranis(ortam, monkeypatch):
    kok, kaynak = ortam
    monkeypatch.setitem(pd_.SINIF_ONEKI, "deger", "")
    assert len(pd_._sinif_klasorleri(kaynak)) == 3 and pd_._sinif_kimligi("N_K") == "n_k"
