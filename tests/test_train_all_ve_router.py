import shutil

import pandas as pd
import pytest
import yaml

from conftest import KOK, ornek_ayar
from src import registry, router, train_all
from src.config import yapilandirma_olustur
from src.hatalar import RouterHazirDegilHatasi
from test_registry import kayit


def _config_yaz(klasor, plant, **ek):
    ham = ornek_ayar(klasor, plant_id=plant, **ek)
    (klasor / f"{plant}.yaml").write_text(yaml.safe_dump(ham, allow_unicode=True), encoding="utf-8")


@pytest.fixture
def ortam(tmp_path):
    cfgler = tmp_path / "configs"
    cfgler.mkdir()
    _config_yaz(cfgler, "asma")
    _config_yaz(cfgler, "kahve")
    _config_yaz(cfgler, "bitki_turu", role="router")
    reg = tmp_path / "registry.json"
    return cfgler, reg


def _eylemler(plan):
    return {p.plant_id: p.eylem for p in plan}


def test_secim_bayragi_yoksa_hicbir_sey_egitilmez(ortam):
    cfgler, reg = ortam
    assert set(_eylemler(train_all.planla(cfgler, reg)).values()) == {"atla"}


def test_all_router_haric_uzman_configleri_secer(ortam):
    cfgler, reg = ortam
    assert _eylemler(train_all.planla(cfgler, reg, hepsi=True)) == {
        "asma": "egit", "kahve": "egit", "bitki_turu": "atla"}
    assert _eylemler(train_all.planla(cfgler, reg, hepsi=True, router_dahil=True))["bitki_turu"] == "egit"


def test_only_tek_bitki(ortam):
    cfgler, reg = ortam
    assert _eylemler(train_all.planla(cfgler, reg, only=["kahve"])) == {
        "asma": "atla", "bitki_turu": "atla", "kahve": "egit"}


def test_skip_existing_modeli_olani_atlar(ortam):
    cfgler, reg = ortam
    registry.kayit_ekle(kayit("asma"), reg)
    assert _eylemler(train_all.planla(cfgler, reg, mevcut_olani_atla=True))["asma"] == "atla"
    assert _eylemler(train_all.planla(cfgler, reg, mevcut_olani_atla=True))["kahve"] == "egit"


def test_changed_degisen_configi_bulur(ortam):
    cfgler, reg = ortam
    cfg = yapilandirma_olustur(ornek_ayar(cfgler, plant_id="asma"))
    registry.kayit_ekle(kayit("asma", config_hash=cfg.ozet_kodu()), reg)
    registry.kayit_ekle(kayit("kahve", config_hash="eskihash"), reg)
    plan = _eylemler(train_all.planla(cfgler, reg, degisenleri_calistir=True))
    assert plan["asma"] == "atla" and plan["kahve"] == "egit"
    # hash'i olmayan eski (legacy) model otomatik yeniden eğitilmez
    registry.kayit_ekle(kayit("kahve", surum="v9", config_hash=None), reg)
    assert _eylemler(train_all.planla(cfgler, reg, degisenleri_calistir=True))["kahve"] == "atla"


def test_bozuk_yaml_digerlerini_engellemez(ortam):
    cfgler, reg = ortam
    (cfgler / "bozuk.yaml").write_text("plant_id: [", encoding="utf-8")
    plan = _eylemler(train_all.planla(cfgler, reg, hepsi=True))
    assert plan["bozuk"] == "hata" and plan["asma"] == "egit"


def test_dry_run_egitim_baslatmaz(ortam, monkeypatch, capsys):
    cfgler, reg = ortam
    monkeypatch.setattr(train_all.subprocess, "run", lambda *a, **k: pytest.fail("eğitim başlatıldı"))
    assert train_all.main(["--dry-run", "--all", "--registry", str(reg), "--configs", str(cfgler)]) == 0
    assert "hiçbir eğitim başlatılmadı" in capsys.readouterr().out


def test_bir_egitim_cokerse_digeri_calisir(ortam, monkeypatch):
    cfgler, reg = ortam
    plan = train_all.planla(cfgler, reg, hepsi=True)
    cagrilar = []

    class Sonuc:
        def __init__(self, kod):
            self.returncode = kod

    def sahte_run(komut, **_):
        cagrilar.append(komut[-1])
        return Sonuc(1 if "asma" in komut[-1] else 0)

    monkeypatch.setattr(train_all.subprocess, "run", sahte_run)
    sonuclar = {s["plant_id"]: s["sonuc"] for s in train_all.calistir(plan)}
    assert sonuclar["asma"] == "BAŞARISIZ" and sonuclar["kahve"] == "BAŞARILI" and len(cagrilar) == 2


# ------------------------------ router ------------------------------
@pytest.fixture
def router_cfg():
    from src import config
    return config.yukle(KOK / "configs" / "bitki_turu.yaml")


def test_router_veri_yoksa_acik_hata(router_cfg, tmp_path, monkeypatch):
    cfg = yapilandirma_olustur({**router_cfg.sozluk(), "split_csv": str(tmp_path / "yok.csv")})
    with pytest.raises(RouterHazirDegilHatasi, match="Manifest dosyası yok"):
        router.veri_hazir_mi_kontrol_et(cfg)


def test_router_bilinmiyor_icin_kaynak_zorunlu(router_cfg, tmp_path):
    satirlar = []
    for sinif in ("asma", "kahve", "diger_bilinmiyor"):
        for i in range(100):
            satirlar.append({"dosya_yolu": str(tmp_path / f"{sinif}{i}.jpg"), "bitki_sinifi": sinif,
                             "benzerlik_grubu": len(satirlar), "kaynak": "" if sinif == "diger_bilinmiyor" else "x",
                             "lisans_veya_izin_notu": "", "bolum": "egitim"})
    yol = tmp_path / "manifest.csv"
    pd.DataFrame(satirlar).to_csv(yol, index=False)
    cfg = yapilandirma_olustur({**router_cfg.sozluk(), "split_csv": str(yol)})
    durum = router.veri_durumu(cfg)
    assert not durum["hazir"] and any("kaynak veya lisans" in e for e in durum["eksikler"])


def test_router_modeli_yokken_fallback_mesaji(tmp_path):
    with pytest.raises(RouterHazirDegilHatasi, match="--plant"):
        router.bitkiyi_belirle(tmp_path / "x.jpg", registry_yolu=tmp_path / "registry.json")


def test_router_egitimi_veri_yokken_baslamaz(router_cfg, tmp_path):
    from src import training
    cfg = yapilandirma_olustur({**router_cfg.sozluk(), "split_csv": str(tmp_path / "yok.csv")})
    with pytest.raises(RouterHazirDegilHatasi):
        training.egit(cfg, cihaz_tercihi="cpu", log=lambda *_: None)


def test_hazirlik_klasorleri_ve_sablon_olusur_mevcut_dosyaya_dokunmaz(tmp_path):
    router.hazirlik_klasorlerini_olustur(kok=tmp_path / "router")
    assert (tmp_path / "router" / "diger_bilinmiyor").is_dir()
    sablon = tmp_path / "router" / "router_manifest_sablonu.csv"
    assert sablon.read_text(encoding="utf-8-sig").strip().split(",") == list(router.MANIFEST_SUTUNLARI)
    sablon.write_text("elle", encoding="utf-8")
    router.hazirlik_klasorlerini_olustur(kok=tmp_path / "router")
    assert sablon.read_text(encoding="utf-8") == "elle"
