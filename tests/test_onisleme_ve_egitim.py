"""Ön işleme kuralları ve çok küçük CPU uçtan uca denemesi (gerçek/uzun eğitim DEĞİL)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from conftest import ornek_ayar, sentetik_tablo
from src import evaluate, registry, training
from src.hatalar import KayitDefteriHatasi
from src.config import yapilandirma_olustur
from src.hatalar import VeriGuvenligiHatasi
from src.preprocessing import (KareyeTamamla, YaprakBolgesiniKirp, egitim_donusumu, goruntuleri_hazirla,
                               hazirlama_donusumu)


def test_varsayilan_egitim_donusumunde_yalniz_yatay_cevirme(cfg):
    turler = [type(t) for t in egitim_donusumu(cfg).transforms]
    assert transforms.RandomHorizontalFlip in turler
    for yasak in (transforms.RandomVerticalFlip, transforms.RandomRotation, transforms.ColorJitter):
        assert yasak not in turler


def test_renk_artirmasi_yalniz_acik_ayarla_eklenir(tmp_path):
    cfg = yapilandirma_olustur(ornek_ayar(tmp_path, augmentation={"color_jitter": {"brightness": 0.1}}))
    assert transforms.ColorJitter in [type(t) for t in egitim_donusumu(cfg).transforms]


def test_kareye_tamamlama_oran_korur_ve_hazirlama_boyutu_dogru(cfg):
    kare = KareyeTamamla()(Image.new("RGB", (100, 40), (10, 200, 10)))
    assert kare.size == (100, 100)
    assert hazirlama_donusumu(cfg)(Image.new("RGB", (100, 40))).size == (32, 32)


def test_yaprak_kirpma_yesil_bolgeyi_bulur():
    dizi = np.full((200, 200, 3), 255, dtype=np.uint8)
    dizi[50:120, 60:100] = (30, 160, 40)
    kirpilmis = YaprakBolgesiniKirp()(Image.fromarray(dizi))
    assert kirpilmis.size[0] < 200 and kirpilmis.size[1] < 200


def test_hazir_goruntuler_yeniden_uretilmez_ve_boyut_degisirse_durur(cfg, tmp_path):
    tablo = sentetik_tablo(tmp_path)
    log = lambda *_: None  # noqa: E731
    ilk = goruntuleri_hazirla(tablo, cfg, log=log)
    yol = ilk[cfg.prepared_image_column].iloc[0]
    zaman = Path(yol).stat().st_mtime_ns
    goruntuleri_hazirla(tablo, cfg, log=log)
    assert Path(yol).stat().st_mtime_ns == zaman  # ikinci çalıştırmada dokunulmadı
    buyuk = yapilandirma_olustur({**cfg.sozluk(), "image_size": 64})
    with pytest.raises(VeriGuvenligiHatasi, match="farklı ön işleme"):
        goruntuleri_hazirla(tablo, buyuk, log=log)


def test_mini_egitim_kayit_ve_degerlendirme_uctan_uca(tmp_path):
    """3 sınıf, 27 küçük görüntü, CPU, 1+1 epoch: tüm boru hattını saniyeler içinde doğrular."""
    tablo = sentetik_tablo(tmp_path)
    tablo.to_csv(tmp_path / "bolumler.csv", index=False)
    cfg = yapilandirma_olustur(ornek_ayar(
        tmp_path, pretrained=False, batch_size=3, stage1_epochs=1, fine_tune_epochs=1, use_class_weights=True,
        confidence_threshold_mode="validation", threshold_target_accuracy=0.01, threshold_min_auto_rate=0.0))
    log = lambda *_: None  # noqa: E731

    sonuc = training.egit(cfg, "mini", cihaz_tercihi="cpu", log=log)
    model_yolu = sonuc["model_path"]
    assert model_yolu.exists() and sonuc["status"] == "aday"  # hiçbir model kendiliğinden aktif olmaz

    ck = torch.load(model_yolu, map_location="cpu", weights_only=True)
    for anahtar in ("model_state_dict", "epoch", "dogrulama_kaybi", "dogrulama_dogrulugu", "sinif_adlari",
                    "turkce_sinif_adlari", "sinif_sayisi", "goruntu_boyutu", "yapilandirma"):
        assert anahtar in ck
    rapor = sonuc["report_directory"]
    for dosya in ("01_sinif_dagilimi.csv", "01_veri_analizi_ozeti.json", "02_sinif_agirliklari.csv",
                  "02_veri_bolme_bilgileri.json", "02_veri_bolumleri_ozeti.csv", "02_veri_sizintisi_kontrolu.csv",
                  "03_egitim_gecmisi.csv", "03_dogrulama_guven_esigi_tablosu.csv"):
        assert (rapor / dosya).exists(), dosya
    # test henüz kullanılmadı
    surum = sonuc["model_version"]
    kayit = registry.kayit_bul("deneme", surum, cfg.registry_yolu())
    assert kayit["test_accuracy"] is None and kayit["validation_accuracy"] is not None
    assert kayit["validation_samples"] == 9 and kayit["confidence_threshold_note"]  # küçük küme uyarısı
    assert kayit["data_info"]["split_csv_sha256"] and kayit["data_info"]["bolum_sayilari"]["test"] == 9
    assert (rapor / "02_yakin_komsu_kontrolu.csv").exists()

    _yaml_hazirla(cfg)
    ozet = evaluate.degerlendir("deneme", surum, registry_yolu=cfg.registry_yolu(), cihaz_tercihi="cpu", log=log)
    assert ozet["test_goruntu_sayisi"] == 9
    for dosya in ("04_model_test_sonuclari.csv", "04_model_performans_ozeti.json", "04_karisiklik_matrisi.csv",
                  "04_karisiklik_matrisi.png", "04_yuksek_guvenli_yanlis_tahminler.csv"):
        assert (rapor / dosya).exists(), dosya
    k = registry.kayit_bul("deneme", surum, cfg.registry_yolu())
    assert k["group_based_test_accuracy"] is not None and len(k["test_accuracy_ci95"]) == 2
    assert (rapor / "04_sinif_bazli_sonuclar.csv").exists()
    assert ozet["test_dogrulugu_guven_araligi95"][0] <= ozet["test_dogrulugu"] <= ozet["test_dogrulugu_guven_araligi95"][1]
    with pytest.raises(KayitDefteriHatasi, match="zaten kayıtlı"):  # test tekrar tekrar kullanılamaz
        evaluate.degerlendir("deneme", surum, registry_yolu=cfg.registry_yolu(), cihaz_tercihi="cpu", log=log)


def _yaml_hazirla(cfg):
    """evaluate, registry'deki config_path'ten YAML okur; geçici YAML yaz ve kayda işle."""
    import yaml
    yol = cfg.mutlak(cfg.registry_path).parent / "deneme.yaml"
    yol.write_text(yaml.safe_dump(cfg.sozluk(), allow_unicode=True), encoding="utf-8")
    veri = registry.yukle(cfg.registry_yolu())
    for k in veri["models"]:
        k["config_path"] = str(yol)
    registry.kaydet(veri, cfg.registry_yolu())
