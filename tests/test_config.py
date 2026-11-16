import pytest
import yaml

from conftest import KOK, ornek_ayar
from src import config
from src.hatalar import YapilandirmaHatasi

ZORUNLU_YAML_ALANLARI = [
    "plant_id", "display_name", "split_csv", "class_info_json", "prepared_image_column",
    "raw_image_column", "label_column", "group_column", "split_column", "train_split_name",
    "validation_split_name", "test_split_name", "model_architecture", "image_size", "batch_size",
    "num_workers", "stage1_epochs", "fine_tune_epochs", "early_stopping_patience",
    "stage1_learning_rate", "backbone_learning_rate", "classifier_learning_rate", "weight_decay",
    "confidence_threshold", "use_class_weights", "output_model_directory", "report_directory",
    "random_seed",
]


@pytest.mark.parametrize("ad", ["asma", "kahve"])
def test_gercek_uzman_yaml_okunur_ve_tum_alanlari_icerir(ad):
    ham = yaml.safe_load((KOK / "configs" / f"{ad}.yaml").read_text(encoding="utf-8"))
    assert [a for a in ZORUNLU_YAML_ALANLARI if a not in ham] == []
    cfg = config.yukle(KOK / "configs" / f"{ad}.yaml")
    assert cfg.plant_id == ad and cfg.model_architecture == "resnet18" and cfg.num_workers == 0
    assert cfg.confidence_threshold == 0.70 and cfg.image_size == 224


def test_router_yaml_okunur():
    cfg = config.yukle(KOK / "configs" / "bitki_turu.yaml")
    assert cfg.role == "router" and cfg.classes == ["asma", "kahve", "diger_bilinmiyor"]


def test_sinif_bilgisi_json_ve_satir_ici(cfg):
    assert config.sinif_bilgisi_yukle(cfg).turkce_adlar == ["Sınıf A", "Sınıf B", "Sınıf C"]
    kahve = config.sinif_bilgisi_yukle(config.yukle(KOK / "configs" / "kahve.yaml"))
    assert kahve.sayi == 9 and kahve.turkce_adlar[2] == "Sağlıklı Kahve Yaprağı"


def test_varsayilanlar_renk_artirmasi_kapali_ve_workers_sifir(cfg):
    assert cfg.num_workers == 0
    assert cfg.augmentation == {"horizontal_flip": True, "vertical_flip": False,
                                "rotation_degrees": 0, "color_jitter": False}


def test_eksik_zorunlu_alan_hata_verir(tmp_path):
    ham = ornek_ayar(tmp_path)
    del ham["label_column"]
    with pytest.raises(YapilandirmaHatasi, match="label_column"):
        config.yapilandirma_olustur(ham)


def test_bilinmeyen_anahtar_yazim_hatasi_yakalanir(tmp_path):
    with pytest.raises(YapilandirmaHatasi, match="batch_sizee"):
        config.yapilandirma_olustur(ornek_ayar(tmp_path, batch_sizee=8))


@pytest.mark.parametrize("anahtar,deger", [("confidence_threshold", 1.5), ("batch_size", 0),
                                           ("model_architecture", "vgg16"), ("plant_id", "Domates Bitkisi")])
def test_gecersiz_degerler_reddedilir(tmp_path, anahtar, deger):
    with pytest.raises(YapilandirmaHatasi):
        config.yapilandirma_olustur(ornek_ayar(tmp_path, **{anahtar: deger}))


def test_renk_artirmasi_yalniz_acikca_acilirsa_etkin(tmp_path):
    cfg = config.yapilandirma_olustur(ornek_ayar(
        tmp_path, augmentation={"color_jitter": {"brightness": 0.1}}))
    assert cfg.augmentation["color_jitter"] == {"brightness": 0.1}


def test_yukle_olmayan_dosya():
    with pytest.raises(FileNotFoundError):
        config.yukle("configs/yok_boyle_bir_dosya.yaml")


def test_ozet_kodu_ayar_degisince_degisir(tmp_path):
    a = config.yapilandirma_olustur(ornek_ayar(tmp_path))
    b = config.yapilandirma_olustur(ornek_ayar(tmp_path, batch_size=8))
    assert a.ozet_kodu() == config.yapilandirma_olustur(ornek_ayar(tmp_path)).ozet_kodu()
    assert a.ozet_kodu() != b.ozet_kodu()
