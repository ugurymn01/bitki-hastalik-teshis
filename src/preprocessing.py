"""Görüntü hazırlama (yaprak kırpma, kareye tamamlama, yeniden boyutlandırma) ve dönüşümler.

Mevcut projede karar verilen dönüşümler korunur. Renk değiştiren artırmalar
(ColorJitter vb.) yalnızca YAML'da açıkça etkinleştirilirse uygulanır.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from torchvision import transforms

from src.config import PROJE_KOKU, Yapilandirma
from src.datasets import yolu_coz
from src.hatalar import VeriGuvenligiHatasi

IMAGENET_ORTALAMA = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
HAZIRLAMA_AYAR_DOSYASI = "hazirlama_ayarlari.json"


class RGBDonustur:
    """EXIF yönünü uygular ve görüntüyü RGB'ye çevirir."""

    def __call__(self, goruntu):
        return ImageOps.exif_transpose(goruntu).convert("RGB")


class YaprakBolgesiniKirp:
    def __init__(self, en_buyuk_boyut=600, doygunluk_esigi=30, kenar_payi=0.08):
        self.en_buyuk_boyut = en_buyuk_boyut
        self.doygunluk_esigi = doygunluk_esigi
        self.kenar_payi = kenar_payi

    def __call__(self, goruntu):
        goruntu = ImageOps.exif_transpose(goruntu).convert("RGB")
        goruntu.thumbnail((self.en_buyuk_boyut, self.en_buyuk_boyut))
        rgb = np.asarray(goruntu)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        renk_tonu = hsv[:, :, 0]
        doygunluk = hsv[:, :, 1]
        yaprak_rengi = (renk_tonu < 100) | (renk_tonu > 170)
        maske = ((doygunluk > self.doygunluk_esigi) & yaprak_rengi).astype(np.uint8) * 255

        cekirdek = np.ones((5, 5), dtype=np.uint8)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)
        konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not konturlar:
            return goruntu

        x, y, genislik, yukseklik = cv2.boundingRect(max(konturlar, key=cv2.contourArea))
        pay = int(max(genislik, yukseklik) * self.kenar_payi)
        x1, y1 = max(0, x - pay), max(0, y - pay)
        x2 = min(goruntu.width, x + genislik + pay)
        y2 = min(goruntu.height, y + yukseklik + pay)
        return goruntu.crop((x1, y1, x2, y2))


class KareyeTamamla:
    """Görüntüyü bozmadan (en-boy oranını koruyarak) kareye tamamlar."""

    def __init__(self, dolgu=(255, 255, 255)):
        self.dolgu = tuple(dolgu)

    def __call__(self, goruntu):
        genislik, yukseklik = goruntu.size
        kenar = max(genislik, yukseklik)
        sol = (kenar - genislik) // 2
        ust = (kenar - yukseklik) // 2
        sag = kenar - genislik - sol
        alt = kenar - yukseklik - ust
        return ImageOps.expand(goruntu, border=(sol, ust, sag, alt), fill=self.dolgu)


def hazirlama_donusumu(cfg: Yapilandirma) -> transforms.Compose:
    """Bir kez uygulanan, görüntüyü image_size x image_size'a getiren hazırlama adımları."""
    ayar = cfg.preprocessing
    adimlar = [RGBDonustur()]
    if ayar["crop_leaf"]:
        adimlar.append(YaprakBolgesiniKirp(
            en_buyuk_boyut=ayar["leaf_max_side"],
            doygunluk_esigi=ayar["leaf_saturation_threshold"],
            kenar_payi=ayar["leaf_margin_ratio"],
        ))
    if ayar["pad_to_square"]:
        adimlar.append(KareyeTamamla(dolgu=ayar["pad_color"]))
    adimlar.append(transforms.Resize((cfg.image_size, cfg.image_size), antialias=True))
    return transforms.Compose(adimlar)


def egitim_donusumu(cfg: Yapilandirma) -> transforms.Compose:
    """Eğitim artırmaları. Varsayılan: yalnızca RandomHorizontalFlip."""
    ayar = cfg.augmentation
    adimlar = []
    if ayar["horizontal_flip"]:
        adimlar.append(transforms.RandomHorizontalFlip(p=0.5))
    if ayar["vertical_flip"]:
        adimlar.append(transforms.RandomVerticalFlip(p=0.5))
    if ayar["rotation_degrees"]:
        adimlar.append(transforms.RandomRotation(degrees=ayar["rotation_degrees"]))
    if ayar["color_jitter"]:
        adimlar.append(transforms.ColorJitter(**ayar["color_jitter"]))
    adimlar += [transforms.ToTensor(), transforms.Normalize(IMAGENET_ORTALAMA, IMAGENET_STD)]
    return transforms.Compose(adimlar)


def degerlendirme_donusumu(cfg: Yapilandirma | None = None) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_ORTALAMA, IMAGENET_STD),
    ])


def renk_artirma_etkin_mi(cfg: Yapilandirma) -> bool:
    return bool(cfg.augmentation["color_jitter"])


def hazirlama_imzasi(cfg: Yapilandirma) -> str:
    """Hazır görüntülerin hangi ayarlarla üretildiğini ayırt eden kısa özet."""
    metin = json.dumps({"preprocessing": cfg.preprocessing, "image_size": cfg.image_size},
                       sort_keys=True)
    return hashlib.sha256(metin.encode("utf-8")).hexdigest()[:16]


def tek_goruntuyu_hazirla(goruntu_yolu: str | Path, cfg: Yapilandirma) -> Image.Image:
    """Tahmin için tek görüntüyü eğitimdekiyle aynı hazırlama adımlarından geçirir."""
    with Image.open(goruntu_yolu) as goruntu:
        return hazirlama_donusumu(cfg)(goruntu)


def _hazirlama_ayarini_kontrol_et(klasor: Path, cfg: Yapilandirma, log) -> None:
    dosya = klasor / HAZIRLAMA_AYAR_DOSYASI
    imza = hazirlama_imzasi(cfg)
    if dosya.exists():
        kayitli = json.loads(dosya.read_text(encoding="utf-8")).get("imza")
        if kayitli != imza:
            raise VeriGuvenligiHatasi(
                f"{klasor} içindeki hazır görüntüler farklı ön işleme ayarlarıyla üretilmiş.\n"
                "Ön işleme veya image_size değiştiyse YAML'da 'prepared_image_directory' için "
                "yeni bir klasör verin (eski görüntüler silinmez, üzerine yazılmaz)."
            )
        return
    mevcut_goruntu = any(klasor.glob("*.png"))
    dosya.write_text(json.dumps({
        "imza": imza,
        "plant_id": cfg.plant_id,
        "image_size": cfg.image_size,
        "preprocessing": cfg.preprocessing,
        "olusturma": datetime.now().isoformat(timespec="seconds"),
        "not": ("Klasörde daha önce hazırlanmış görüntüler vardı; mevcut ayarla "
                "üretildikleri varsayıldı." if mevcut_goruntu else "Yeni klasör."),
    }, ensure_ascii=False, indent=4), encoding="utf-8")
    if mevcut_goruntu:
        log(f"  Not: {klasor.name} klasöründeki eski hazır görüntüler mevcut ayarla üretilmiş "
            f"varsayıldı ({HAZIRLAMA_AYAR_DOSYASI} yazıldı).")


def hazir_dosya_adi(plant_id: str, ham_yol: str | Path) -> str:
    """Hazır görüntü adı HAM DOSYANIN KİMLİĞİNDEN türetilir (satır sırasından değil).

    Satır sırasına bağlı adlar, farklı bölme tabloları aynı klasörü paylaşınca yanlış görüntü
    eşleşmesine yol açar. Ad: ham yolun (proje köküne göre) ve boyutunun özeti.
    """
    yol = Path(str(ham_yol))
    try:
        anahtar = yol.resolve().relative_to(PROJE_KOKU).as_posix()
    except ValueError:
        anahtar = yol.as_posix()
    boyut = yol.stat().st_size if yol.exists() else -1
    ozet = hashlib.sha1(f"{anahtar}|{boyut}".encode("utf-8")).hexdigest()[:16]
    return f"{plant_id}_{ozet}.png"


def hazir_ornek_dogrula(tablo: pd.DataFrame, cfg: Yapilandirma, bolumler=None, n: int = 8,
                        esik: float = 12.0) -> int:
    """Rastgele birkaç hazır görüntüyü ham halinden yeniden üretip karşılaştırır.

    Yanlış/eski bir hazır görüntü (başka bir görüntüye ait dosya) piksel farkıyla yakalanır.
    Döndürdüğü değer: kontrol edilen görüntü sayısı.
    """
    secim = tablo if bolumler is None else tablo[tablo[cfg.split_column].isin(bolumler)]
    adaylar = [i for i in secim.index
               if Path(str(tablo.loc[i, cfg.raw_image_column])).exists()
               and Path(str(tablo.loc[i, cfg.prepared_image_column])).exists()]
    if not adaylar:
        return 0
    donusum = hazirlama_donusumu(cfg)
    kontrol = random.Random(cfg.random_seed).sample(adaylar, min(n, len(adaylar)))
    for i in kontrol:
        with Image.open(tablo.loc[i, cfg.raw_image_column]) as g:
            beklenen = np.asarray(donusum(g).convert("RGB"), dtype=np.int16)
        with Image.open(tablo.loc[i, cfg.prepared_image_column]) as h:
            var = np.asarray(h.convert("RGB"), dtype=np.int16)
        if beklenen.shape != var.shape or float(np.abs(beklenen - var).mean()) > esik:
            raise VeriGuvenligiHatasi(
                "Hazır görüntü ham görüntüyle uyuşmuyor (yanlış/eski hazır dosya):\n"
                f"  ham:  {tablo.loc[i, cfg.raw_image_column]}\n  hazır: {tablo.loc[i, cfg.prepared_image_column]}\n"
                "'prepared_image_directory' için yeni bir klasör verin; eğitim/değerlendirme durduruldu.")
    return len(kontrol)


def goruntuleri_hazirla(tablo: pd.DataFrame, cfg: Yapilandirma,
                        bolumler: tuple | list | None = None, log=print) -> pd.DataFrame:
    """Görüntüleri bir kez hazırlar; hazır olanları yeniden üretmez.

    Hazır dosya adı: <plant_id>_<ham dosya kimliği özeti>.png (satır sırasından bağımsız; bkz. hazir_dosya_adi).
    Her çalıştırmada rastgele örnekler ham halleriyle karşılaştırılarak doğrulanır.
    Yalnızca `bolumler` içindeki satırlar üretilir (örn. eğitim sırasında test hazırlanmaz).
    """
    tablo = tablo.reset_index(drop=True).copy()
    klasor = cfg.hazir_klasor()
    klasor.mkdir(parents=True, exist_ok=True)
    _hazirlama_ayarini_kontrol_et(klasor, cfg, log)

    ham_sutun = cfg.raw_image_column
    hazir_sutun = cfg.prepared_image_column

    # GERİYE DÖNÜK UYUMLULUK: eski bir hazır görüntü tablosu (örn. kahve_model_girdileri.csv) ham yolları
    # BİREBİR aynı sırayla eşleşiyorsa onun hazır dosya adları kullanılır (eski satır-sırası adlarıyla üretilmiş
    # görüntüler yeniden üretilmez). Eşleşmiyorsa YOK sayılır ve içerik tabanlı güvenli adlandırmaya geçilir;
    # böylece farklı bölme tabloları aynı klasörü paylaşsa bile yanlış eşleşme olmaz.
    onceki = None
    girdi_csv = cfg.model_input_csv and cfg.model_girdi_csv_yolu()
    if girdi_csv and girdi_csv.exists():
        aday = pd.read_csv(girdi_csv, encoding="utf-8-sig")
        if (hazir_sutun in aday.columns and ham_sutun in aday.columns and len(aday) == len(tablo)
                and (aday[ham_sutun].map(yolu_coz).values == tablo[ham_sutun].map(yolu_coz).values).all()):
            onceki = aday
        else:
            log(f"Not: {girdi_csv.name} bu bölme tablosuyla birebir eşleşmiyor; kullanılmadı "
                "(içerik tabanlı hazır görüntü adları kullanılacak).")

    hazir_yollar, eksik_ham, hazirlanan = [], [], 0
    donusum = None
    for sira in range(len(tablo)):
        if onceki is not None:
            hedef = klasor / Path(str(onceki.loc[sira, hazir_sutun])).name
        else:
            hedef = klasor / hazir_dosya_adi(cfg.plant_id, tablo.loc[sira, ham_sutun])
        hazir_yollar.append(str(hedef))

        if bolumler is not None and tablo.loc[sira, cfg.split_column] not in bolumler:
            continue
        if hedef.exists():
            with Image.open(hedef) as var_olan:
                if var_olan.size != (cfg.image_size, cfg.image_size):
                    raise VeriGuvenligiHatasi(
                        f"{hedef.name} boyutu {var_olan.size}; image_size={cfg.image_size} bekleniyordu. "
                        "Hazır görüntü klasörü farklı bir boyutla üretilmiş; yeni bir "
                        "'prepared_image_directory' kullanın."
                    )
            continue

        ham = Path(str(tablo.loc[sira, ham_sutun]))
        if not ham.exists():
            eksik_ham.append(str(ham))
            continue
        if donusum is None:
            donusum = hazirlama_donusumu(cfg)
        with Image.open(ham) as goruntu:
            donusum(goruntu).save(hedef, format="PNG", optimize=True)
        hazirlanan += 1

    if eksik_ham:
        ornek = "\n    ".join(eksik_ham[:5])
        raise VeriGuvenligiHatasi(
            f"{len(eksik_ham)} ham görüntü bulunamadı ve hazır karşılığı da yok. Örnekler:\n    {ornek}")

    tablo[hazir_sutun] = hazir_yollar
    log(f"Görüntü hazırlama: {hazirlanan} yeni görüntü üretildi; mevcut hazır görüntüler yeniden üretilmedi.")
    dogrulanan = hazir_ornek_dogrula(tablo, cfg, bolumler)
    if dogrulanan:
        log(f"Hazır görüntü doğrulaması: {dogrulanan} rastgele örnek ham görüntüyle eşleşti.")
    return tablo
