"""Yeni bitki verisini güvenle hazırlamak için ortak araç.

Ham görüntüleri, mevcut bölünmeleri veya modelleri DEĞİŞTİRMEZ; mevcut bir CSV'nin üzerine yazmaz
(yeni bir bölme için `--suffix _v2` gibi yeni bir ad verilir).

Benzerlik gruplama: dHash+pHash uzaklığı eşiklerin ikisini de sağlayan, AYNI SINIFTAKİ görüntüler
tek grupta birleştirilir (varsayılan eşikler gevşektir: 8/12). Katı eşikler (4/8) aynı nesnenin
hafif kaydırılmış tekrar çekimlerini kaçırdığı için yeterli bulunmadı. Farklı sınıflı yakın çiftler
birleştirilmez, olası etiket çelişkisi olarak raporlanır.
Bölme dışa aktarılınca, CSV'ye bakmadan görüntüler yeniden hash'lenerek bağımsız bir sızıntı kontrolü yapılır.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


PROJE_KOKU = Path(__file__).resolve().parents[1]
if str(PROJE_KOKU) not in sys.path:  # `python src/prepare_dataset.py` olarak çalıştırılabilsin
    sys.path.insert(0, str(PROJE_KOKU))
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
from src.benzerlik import GEVSEK_DHASH, GEVSEK_PHASH  # noqa: E402
from src import benzerlik as _benzerlik  # noqa: E402

# Komut satırından (--dhash-threshold/--phash-threshold) değiştirilebilir.
ESIKLER = {"dhash": GEVSEK_DHASH, "phash": GEVSEK_PHASH, "embedding": _benzerlik.VARSAYILAN_EMBEDDING_ESIGI}


# Birden fazla bitkinin sınıf klasörleri tek bir ham klasörde duruyorsa (örn. OLID I: tomato__N_K,
# eggplant__MIT ...) yalnızca bu önekle başlayan sınıf klasörleri okunur. Boş = hepsi.
SINIF_ONEKI = {"deger": ""}


# Bölmeye alınacak görüntüler için İSTEĞE BAĞLI süzgeç. Varsayılan: kısıt YOK (her görüntü kabul edilir).
# Her veri setinin kuralı farklı olduğundan değerler komuttan gelir (--extensions, --exact-size, --min-edge).
SURUZGEC = {"uzantilar": None, "tam_boyut": None, "en_kucuk_kenar": 0}


def suzgec_ozeti() -> dict:
    """Raporlara yazılan süzgeç özeti (sonradan ne yapıldığı anlaşılsın diye)."""
    return {
        "uzantilar": sorted(SURUZGEC["uzantilar"]) if SURUZGEC["uzantilar"] else "hepsi",
        "tam_boyut": list(SURUZGEC["tam_boyut"]) if SURUZGEC["tam_boyut"] else "kısıt yok",
        "en_kucuk_kenar": SURUZGEC["en_kucuk_kenar"] or "kısıt yok",
    }


def suzgec_aktif_mi() -> bool:
    return bool(SURUZGEC["uzantilar"] or SURUZGEC["tam_boyut"] or SURUZGEC["en_kucuk_kenar"])


def suzgece_uyuyor_mu(yol: Path) -> bool:
    """Görüntü, komutta verilen süzgece uyuyor mu? (Boyut yalnızca dosya başlığından okunur, hızlıdır.)"""
    if SURUZGEC["uzantilar"] and yol.suffix.lower() not in SURUZGEC["uzantilar"]:
        return False
    if SURUZGEC["tam_boyut"] or SURUZGEC["en_kucuk_kenar"]:
        with Image.open(yol) as goruntu:
            boyut = goruntu.size
        if SURUZGEC["tam_boyut"] and tuple(boyut) != tuple(SURUZGEC["tam_boyut"]):
            return False
        if SURUZGEC["en_kucuk_kenar"] and min(boyut) < SURUZGEC["en_kucuk_kenar"]:
            return False
    return True


def _sinif_klasorleri(kaynak: Path) -> list[Path]:
    """Ham klasördeki sınıf klasörleri (varsa SINIF_ONEKI ile filtrelenmiş)."""
    onek = SINIF_ONEKI["deger"]
    return sorted(y for y in kaynak.iterdir() if y.is_dir() and y.name.startswith(onek))


def kaynak_goruntuleri(kaynak: Path) -> list[Path]:
    """Seçilen sınıf klasörlerindeki bütün görüntüler."""
    return [d for klasor in _sinif_klasorleri(kaynak) for d in goruntu_dosyalari(klasor)]


def goruntu_dosyalari(klasor: Path) -> list[Path]:
    return sorted(
        yol for yol in klasor.rglob("*")
        if yol.is_file() and yol.suffix.lower() in GORUNTU_UZANTILARI
    )


def envanter_olustur(plant_id: str, kaynak: Path) -> dict:
    sinif_klasorleri = _sinif_klasorleri(kaynak)
    siniflar = []
    tum_dosyalar: list[Path] = []

    for klasor in sinif_klasorleri:
        dosyalar = goruntu_dosyalari(klasor)
        tum_dosyalar.extend(dosyalar)
        siniflar.append({"sinif": klasor.name, "goruntu_sayisi": len(dosyalar)})

    uzantilar = Counter(yol.suffix.lower() for yol in tum_dosyalar)
    return {
        "plant_id": plant_id,
        "kaynak_klasor": str(kaynak.relative_to(PROJE_KOKU)),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "sinif_sayisi": len(siniflar),
        "toplam_goruntu_sayisi": len(tum_dosyalar),
        "dosya_turleri": dict(sorted(uzantilar.items())),
        "siniflar": siniflar,
    }


def _goreli_yol(yol: Path) -> str:
    return str(yol.relative_to(PROJE_KOKU))


def goruntu_dogrula(plant_id: str, kaynak: Path) -> dict:
    """Görüntüleri yükleyerek bozuk dosya ve boyut risklerini raporlar."""
    dosyalar = kaynak_goruntuleri(kaynak)
    okunabilir: list[tuple[Path, tuple[int, int]]] = []
    bozuk: list[dict] = []

    for yol in dosyalar:
        try:
            with Image.open(yol) as goruntu:
                goruntu.load()
                boyut = goruntu.size
            okunabilir.append((yol, boyut))
        except (OSError, ValueError, Image.DecompressionBombError) as hata:
            bozuk.append({"dosya_yolu": _goreli_yol(yol), "hata": str(hata)})

    boyut_sayilari = Counter(boyut for _, boyut in okunabilir)
    kucukler = [
        {"dosya_yolu": _goreli_yol(yol), "boyut": list(boyut)}
        for yol, boyut in okunabilir if min(boyut) < 224
    ]
    oran_disi = [
        {"dosya_yolu": _goreli_yol(yol), "boyut": list(boyut)}
        for yol, boyut in okunabilir if max(boyut) / min(boyut) > 2.5
    ]
    kenarlar = [kenar for _, boyut in okunabilir for kenar in boyut]

    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "toplam_goruntu_sayisi": len(dosyalar),
        "okunabilir_goruntu_sayisi": len(okunabilir),
        "bozuk_goruntuler": bozuk,
        "en_sik_10_boyut": [
            {"boyut": list(boyut), "goruntu_sayisi": sayi}
            for boyut, sayi in boyut_sayilari.most_common(10)
        ],
        "en_kucuk_kenar": min(kenarlar) if kenarlar else None,
        "en_buyuk_kenar": max(kenarlar) if kenarlar else None,
        "224ten_kucuk_kenarli_goruntuler": kucukler,
        "2_5ten_buyuk_en_boy_oranli_goruntuler": oran_disi,
    }


def _sha256_hesapla(yol: Path) -> str:
    karmas = hashlib.sha256()
    with yol.open("rb") as dosya:
        for parca in iter(lambda: dosya.read(1024 * 1024), b""):
            karmas.update(parca)
    return karmas.hexdigest()


def birebir_kopyalari_bul(plant_id: str, kaynak: Path) -> dict:
    """Dosya içeriği tamamen aynı olan görüntüleri SHA-256 ile gruplar."""
    gruplar: dict[str, list[Path]] = {}
    for yol in kaynak_goruntuleri(kaynak):
        gruplar.setdefault(_sha256_hesapla(yol), []).append(yol)

    kopya_gruplari = []
    for karma, dosyalar in sorted(gruplar.items()):
        if len(dosyalar) < 2:
            continue
        siniflar = sorted({yol.relative_to(kaynak).parts[0] for yol in dosyalar})
        kopya_gruplari.append({
            "sha256": karma,
            "siniflar": siniflar,
            "dosyalar": [_goreli_yol(yol) for yol in dosyalar],
        })

    celiskililer = [grup for grup in kopya_gruplari if len(grup["siniflar"]) > 1]
    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "taranan_goruntu_sayisi": sum(len(dosyalar) for dosyalar in gruplar.values()),
        "birebir_kopya_grubu_sayisi": len(kopya_gruplari),
        "birebir_kopya_olan_fazladan_dosya_sayisi": sum(len(grup["dosyalar"]) - 1 for grup in kopya_gruplari),
        "farkli_sinif_etiketli_kopya_grubu_sayisi": len(celiskililer),
        "kopya_gruplari": kopya_gruplari,
        "farkli_sinif_etiketli_kopya_gruplari": celiskililer,
    }


class _BirlesikKume:
    def __init__(self, boyut: int) -> None:
        self.ebeveyn = list(range(boyut))

    def bul(self, oge: int) -> int:
        while self.ebeveyn[oge] != oge:
            self.ebeveyn[oge] = self.ebeveyn[self.ebeveyn[oge]]
            oge = self.ebeveyn[oge]
        return oge

    def birlestir(self, ilk: int, ikinci: int) -> None:
        ilk_kok, ikinci_kok = self.bul(ilk), self.bul(ikinci)
        if ilk_kok != ikinci_kok:
            self.ebeveyn[ikinci_kok] = ilk_kok


# Hash hesabı ortak modüldedir (src/benzerlik.py); Windows'ta Unicode yollarda da çalışır.
from src.benzerlik import dhash_ve_phash as _dhash_ve_phash  # noqa: E402
from src.benzerlik import hamming as _hamming  # noqa: E402


def benzer_goruntuleri_bul(plant_id: str, kaynak: Path) -> dict:
    """dHash/pHash VEYA derin gömme benzerliği ile AYNI SINIFTAKİ benzer görüntüleri gruplar; ham veriye dokunmaz.

    Eşikler eğitim hiperparametresi değildir (ESIKLER). Farklı sınıflı yakın çiftler gruplara
    katılmaz; 'farkli_sinif_etiketli_yakin_ciftler' altında olası etiket çelişkisi olarak listelenir.
    """
    dhash_esigi, phash_esigi, gomme_esigi = ESIKLER["dhash"], ESIKLER["phash"], ESIKLER["embedding"]
    farkli_sinifli_ciftler = []
    kayitlar = []
    for yol in kaynak_goruntuleri(kaynak):
        dhash, phash = _dhash_ve_phash(yol)
        kayitlar.append({
            "dosya_yolu": yol,
            "sinif": yol.relative_to(kaynak).parts[0],
            "dhash": dhash,
            "phash": phash,
        })

    gomme = None
    if gomme_esigi:
        try:
            gomme = _benzerlik.gommeleri_hesapla([k["dosya_yolu"] for k in kayitlar])
        except _benzerlik.GommeKullanilamiyor as hata:
            print(f"UYARI: {hata}")

    kume = _BirlesikKume(len(kayitlar))
    aday_ciftler = []
    for ilk in range(len(kayitlar)):
        for ikinci in range(ilk + 1, len(kayitlar)):
            dh_uzaklik = _hamming(kayitlar[ilk]["dhash"], kayitlar[ikinci]["dhash"])
            ph_uzaklik = _hamming(kayitlar[ilk]["phash"], kayitlar[ikinci]["phash"])
            hash_yakin = dh_uzaklik <= dhash_esigi and ph_uzaklik <= phash_esigi
            kosinus = float(gomme[ilk] @ gomme[ikinci]) if gomme is not None else float("nan")
            gomme_yakin = gomme is not None and kosinus >= gomme_esigi
            if not (hash_yakin or gomme_yakin):
                continue
            if kayitlar[ilk]["sinif"] != kayitlar[ikinci]["sinif"]:
                farkli_sinifli_ciftler.append({
                    "ilk_dosya_yolu": _goreli_yol(kayitlar[ilk]["dosya_yolu"]),
                    "ikinci_dosya_yolu": _goreli_yol(kayitlar[ikinci]["dosya_yolu"]),
                    "siniflar": [kayitlar[ilk]["sinif"], kayitlar[ikinci]["sinif"]],
                    "dhash_uzakligi": dh_uzaklik, "phash_uzakligi": ph_uzaklik, "kosinus": kosinus,
                })
                continue
            kume.birlestir(ilk, ikinci)
            aday_ciftler.append({
                "ilk_dosya_yolu": _goreli_yol(kayitlar[ilk]["dosya_yolu"]),
                "ikinci_dosya_yolu": _goreli_yol(kayitlar[ikinci]["dosya_yolu"]),
                "dhash_uzakligi": dh_uzaklik,
                "phash_uzakligi": ph_uzaklik,
                "kosinus": kosinus,
            })

    bilesenler: dict[int, list[int]] = {}
    for sira in range(len(kayitlar)):
        bilesenler.setdefault(kume.bul(sira), []).append(sira)

    gruplar = []
    for uyeler in bilesenler.values():
        if len(uyeler) < 2:
            continue
        siniflar = sorted({kayitlar[sira]["sinif"] for sira in uyeler})
        gruplar.append({
            "benzerlik_grubu": f"near_{len(gruplar) + 1:04d}",
            "siniflar": siniflar,
            "dosyalar": [_goreli_yol(kayitlar[sira]["dosya_yolu"]) for sira in uyeler],
        })

    celiskililer = [grup for grup in gruplar if len(grup["siniflar"]) > 1]
    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "algilama_yontemi": {
            "dhash_esigi": dhash_esigi,
            "phash_esigi": phash_esigi,
            "embedding_kosinus_esigi": gomme_esigi if gomme is not None else None,
            "kural": ("(dHash ve pHash uzaklığı eşiklerin ikisini de sağlamalı) VEYA (ImageNet ResNet18 gömme "
                      "kosinüsü eşik üstünde olmalı) VE iki görüntü aynı sınıfta olmalıdır."),
        },
        "taranan_goruntu_sayisi": len(kayitlar),
        "benzerlik_grubu_sayisi": len(gruplar),
        "benzerlik_grubundaki_goruntu_sayisi": sum(len(grup["dosyalar"]) for grup in gruplar),
        "farkli_sinif_etiketli_benzerlik_grubu_sayisi": len(celiskililer),
        "benzerlik_gruplari": gruplar,
        "farkli_sinif_etiketli_benzerlik_gruplari": celiskililer,
        "farkli_sinif_etiketli_yakin_cift_sayisi": len(farkli_sinifli_ciftler),
        "farkli_sinif_etiketli_yakin_ciftler": farkli_sinifli_ciftler,
        "aday_ciftler": aday_ciftler,
    }


def benzerlik_onizlemesi_olustur(plant_id: str, kaynak: Path) -> tuple[dict, Image.Image]:
    """Benzerlik gruplarını insan gözüyle denetlemek için tek bir kontakt sayfası üretir."""
    sonuc = benzer_goruntuleri_bul(plant_id, kaynak)
    gruplar = sonuc["benzerlik_gruplari"]
    kutu_genisligi, kutu_yuksekligi, baslik_yuksekligi = 180, 160, 44
    satir_yuksekligi = kutu_yuksekligi + baslik_yuksekligi + 28
    sayfa = Image.new("RGB", (760, max(80, 40 + len(gruplar) * satir_yuksekligi)), "white")
    cizim = ImageDraw.Draw(sayfa)

    for satir, grup in enumerate(gruplar):
        ust = 20 + satir * satir_yuksekligi
        cizim.text((10, ust), f"{grup['benzerlik_grubu']} | {', '.join(grup['siniflar'])}", fill="black")
        for sutun, goreli in enumerate(grup["dosyalar"]):
            yol = PROJE_KOKU / goreli
            with Image.open(yol) as goruntu:
                kucuk = ImageOps.contain(goruntu.convert("RGB"), (kutu_genisligi, kutu_yuksekligi))
            sol = 10 + sutun * (kutu_genisligi + 5)
            kutu_ust = ust + 20
            sayfa.paste(kucuk, (sol + (kutu_genisligi - kucuk.width) // 2,
                                kutu_ust + (kutu_yuksekligi - kucuk.height) // 2))
            cizim.rectangle((sol, kutu_ust, sol + kutu_genisligi, kutu_ust + kutu_yuksekligi), outline="gray")
            cizim.text((sol, kutu_ust + kutu_yuksekligi + 3), yol.name[:26], fill="black")

    return sonuc, sayfa


def sinif_ornekleri_onizlemesi_olustur(plant_id: str, kaynak: Path) -> tuple[dict, Image.Image]:
    """Her sınıfın veri görünümünü incelemek için dengeli, sabit örnekler üretir."""
    sinif_klasorleri = _sinif_klasorleri(kaynak)
    ornek_sayisi = 5
    kutu_genisligi, kutu_yuksekligi = 170, 150
    satir_yuksekligi, sol_bosluk = 205, 115
    sayfa = Image.new("RGB", (sol_bosluk + ornek_sayisi * (kutu_genisligi + 5) + 10,
                               20 + len(sinif_klasorleri) * satir_yuksekligi), "white")
    cizim = ImageDraw.Draw(sayfa)
    ozeti = []

    for satir, klasor in enumerate(sinif_klasorleri):
        dosyalar = goruntu_dosyalari(klasor)
        secilenler = [dosyalar[indeks * (len(dosyalar) - 1) // (ornek_sayisi - 1)]
                       for indeks in range(ornek_sayisi)] if len(dosyalar) >= ornek_sayisi else dosyalar
        ust = 15 + satir * satir_yuksekligi
        cizim.text((8, ust + 10), klasor.name, fill="black")
        ozeti.append({"sinif": klasor.name, "ornek_dosyalar": [_goreli_yol(yol) for yol in secilenler]})
        for sutun, yol in enumerate(secilenler):
            with Image.open(yol) as goruntu:
                kucuk = ImageOps.contain(goruntu.convert("RGB"), (kutu_genisligi, kutu_yuksekligi))
            sol = sol_bosluk + sutun * (kutu_genisligi + 5)
            kutu_ust = ust
            sayfa.paste(kucuk, (sol + (kutu_genisligi - kucuk.width) // 2,
                                kutu_ust + (kutu_yuksekligi - kucuk.height) // 2))
            cizim.rectangle((sol, kutu_ust, sol + kutu_genisligi, kutu_ust + kutu_yuksekligi), outline="gray")
            cizim.text((sol, kutu_ust + kutu_yuksekligi + 4), yol.name[:24], fill="black")

    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "sinif_basina_ornek_sayisi": ornek_sayisi,
        "siniflar": ozeti,
    }, sayfa


def sinif_stil_dagilimi(plant_id: str, kaynak: Path) -> dict:
    """Sınıfların dosya türü ve görüntü boyutu bakımından kaynak yanlılığını gösterir."""
    siniflar = []
    for klasor in _sinif_klasorleri(kaynak):
        uzantilar: Counter[str] = Counter()
        boyutlar: Counter[tuple[int, int]] = Counter()
        for yol in goruntu_dosyalari(klasor):
            uzantilar[yol.suffix.lower()] += 1
            with Image.open(yol) as goruntu:
                boyutlar[goruntu.size] += 1
        siniflar.append({
            "sinif": klasor.name,
            "toplam_goruntu_sayisi": sum(uzantilar.values()),
            "dosya_turleri": dict(sorted(uzantilar.items())),
            "en_sik_5_boyut": [
                {"boyut": list(boyut), "goruntu_sayisi": sayi}
                for boyut, sayi in boyutlar.most_common(5)
            ],
        })
    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "siniflar": siniflar,
    }


def uyumlu_alt_kume_onizlemesi(plant_id: str, kaynak: Path, haric_siniflar: set[str]) -> tuple[dict, Image.Image]:
    """Aynı dosya türü ve boyuttaki aday eğitim alt kümesini görsel olarak denetler."""
    ornek_sayisi = 5
    satirlar: list[tuple[str, list[Path]]] = []
    for klasor in [y for y in _sinif_klasorleri(kaynak) if y.name not in haric_siniflar]:
        uygun = []
        for yol in goruntu_dosyalari(klasor):
            if suzgece_uyuyor_mu(yol):
                uygun.append(yol)
        satirlar.append((klasor.name, uygun))

    kutu_genisligi, kutu_yuksekligi, sol_bosluk = 170, 150, 115
    sayfa = Image.new("RGB", (sol_bosluk + ornek_sayisi * (kutu_genisligi + 5) + 10,
                               20 + len(satirlar) * 205), "white")
    cizim = ImageDraw.Draw(sayfa)
    ozet_siniflar = []
    for satir, (sinif, dosyalar) in enumerate(satirlar):
        secilenler = [dosyalar[indeks * (len(dosyalar) - 1) // (ornek_sayisi - 1)]
                       for indeks in range(ornek_sayisi)] if len(dosyalar) >= ornek_sayisi else dosyalar
        ust = 15 + satir * 205
        cizim.text((8, ust + 10), sinif, fill="black")
        ozet_siniflar.append({"sinif": sinif, "uygun_goruntu_sayisi": len(dosyalar),
                              "ornek_dosyalar": [_goreli_yol(yol) for yol in secilenler]})
        for sutun, yol in enumerate(secilenler):
            with Image.open(yol) as goruntu:
                kucuk = ImageOps.contain(goruntu.convert("RGB"), (kutu_genisligi, kutu_yuksekligi))
            sol = sol_bosluk + sutun * (kutu_genisligi + 5)
            sayfa.paste(kucuk, (sol + (kutu_genisligi - kucuk.width) // 2,
                                ust + (kutu_yuksekligi - kucuk.height) // 2))
            cizim.rectangle((sol, ust, sol + kutu_genisligi, ust + kutu_yuksekligi), outline="gray")
            cizim.text((sol, ust + kutu_yuksekligi + 4), yol.name[:24], fill="black")

    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "secim_kriterleri": {"uzanti": kriter_uzanti, "boyut": list(kriter_boyut),
                               "haric_siniflar": sorted(haric_siniflar)},
        "siniflar": ozet_siniflar,
        "toplam_uygun_goruntu_sayisi": sum(s["uygun_goruntu_sayisi"] for s in ozet_siniflar),
    }, sayfa


def _uyumlu_alt_kume(kaynak: Path, haric_siniflar: set[str]) -> list[dict]:
    """Bölmeye alınacak görüntüler: komuttaki süzgece (SURUZGEC) uyanlar; süzgeç yoksa hepsi."""
    kayitlar = []
    for klasor in [y for y in _sinif_klasorleri(kaynak) if y.name not in haric_siniflar]:
        for yol in goruntu_dosyalari(klasor):
            if suzgece_uyuyor_mu(yol):
                kayitlar.append({"dosya_yolu": yol, "sinif": klasor.name})
    return kayitlar


def _gruplari_bol(gruplar: dict[str, list[dict]], tohum: int = 42) -> dict[str, str]:
    """Her sınıfta grupları 70/15/15 hedeflerine en yakın biçimde atar."""
    hedef_oranlar = {"egitim": 0.70, "dogrulama": 0.15, "test": 0.15}
    atamalar = {}
    for sinif_sayaci, (sinif, sinif_gruplari) in enumerate(sorted(gruplar.items())):
        rng = random.Random(tohum + sinif_sayaci)
        toplam = sum(len(grup["kayitlar"]) for grup in sinif_gruplari)
        hedefler = {bolum: toplam * oran for bolum, oran in hedef_oranlar.items()}
        sayaclar = {bolum: 0 for bolum in hedef_oranlar}
        sirali = list(sinif_gruplari)
        rng.shuffle(sirali)
        sirali.sort(key=lambda grup: len(grup["kayitlar"]), reverse=True)
        for grup in sirali:
            boyut = len(grup["kayitlar"])
            def puan(bolum: str) -> float:
                return sum((sayaclar[b] + (boyut if b == bolum else 0) - hedefler[b]) ** 2
                           for b in hedef_oranlar)
            bolum = min(hedef_oranlar, key=puan)
            sayaclar[bolum] += boyut
            atamalar[grup["grup"]] = bolum
    return atamalar


def bolunme_taslagi(plant_id: str, kaynak: Path, haric_siniflar: set[str]) -> dict:
    """CSV yazmadan, benzerlik gruplarını bozmayan bölünme planını kontrol eder."""
    kayitlar = _uyumlu_alt_kume(kaynak, haric_siniflar)
    if not kayitlar:
        raise ValueError("Seçim kriterleriyle eşleşen görüntü bulunamadı.")
    benzerlik = benzer_goruntuleri_bul(plant_id, kaynak)
    grup_yolu = {dosya: grup["benzerlik_grubu"]
                  for grup in benzerlik["benzerlik_gruplari"] for dosya in grup["dosyalar"]}
    gruplar: dict[str, dict[str, list[dict]]] = {}
    for kayit in kayitlar:
        goreli = _goreli_yol(kayit["dosya_yolu"])
        grup = grup_yolu.get(goreli, f"tek_{_sha256_hesapla(kayit['dosya_yolu'])[:16]}")
        gruplar.setdefault(kayit["sinif"], {}).setdefault(grup, []).append(kayit)

    duz_gruplar = {sinif: [{"grup": ad, "kayitlar": uyeler} for ad, uyeler in sinif_gruplari.items()]
                    for sinif, sinif_gruplari in gruplar.items()}
    atamalar = _gruplari_bol(duz_gruplar)
    ozet = []
    for sinif, sinif_gruplari in sorted(duz_gruplar.items()):
        bolum_sayilari = Counter()
        for grup in sinif_gruplari:
            bolum_sayilari[atamalar[grup["grup"]]] += len(grup["kayitlar"])
        ozet.append({"sinif": sinif, "grup_sayisi": len(sinif_gruplari),
                     "egitim": bolum_sayilari["egitim"], "dogrulama": bolum_sayilari["dogrulama"],
                     "test": bolum_sayilari["test"], "toplam": sum(bolum_sayilari.values())})

    return {
        "plant_id": plant_id,
        "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "secim_kriterleri": {**suzgec_ozeti(),
                               "haric_siniflar": sorted(haric_siniflar)},
        "bolum_oranlari": {"egitim": 0.70, "dogrulama": 0.15, "test": 0.15},
        "sinif_bolum_ozeti": ozet,
        "toplam_goruntu_sayisi": len(kayitlar),
        "benzerlik_grubu_sizintisi": [],
        "not": "Taslak yalnızca plan üretir; CSV, JSON veya görüntü yazmaz.",
    }


def _sinif_kimligi(kaynak_sinif: str) -> str:
    onek = SINIF_ONEKI["deger"]
    if onek and kaynak_sinif.startswith(onek):
        kaynak_sinif = kaynak_sinif[len(onek):]
    return re.sub(r"[^a-z0-9]+", "_", kaynak_sinif.lower()).strip("_")


def _grup_genisligini_kontrol_et(duz_gruplar: dict, azami_oran: float = 0.10) -> None:
    """Tek bir benzerlik grubu bir sınıfın %10'undan büyükse eşikler fazla gevşektir (her şeyi birleştirir)."""
    for sinif, gruplar in duz_gruplar.items():
        toplam = sum(len(g["kayitlar"]) for g in gruplar)
        en_buyuk = max(len(g["kayitlar"]) for g in gruplar)
        if en_buyuk > max(5, azami_oran * toplam):
            raise ValueError(
                f"'{sinif}' sınıfında {en_buyuk}/{toplam} görüntülük dev bir benzerlik grubu oluştu: eşikler bu "
                "veri için fazla gevşek (farklı nesneler birleşiyor) ve bölme anlamsızlaşır. "
                "Gömme eşiğini yükseltin veya kapatın (--embedding-threshold 0); "
                "önce --step embedding-calibration çalıştırın.")


def gomme_kalibrasyonu(plant_id: str, kaynak: Path) -> tuple[dict, Image.Image]:
    """Gömme eşiğini veri setine göre seçmek için: benzerlik dağılımı, eşik başına grup yapısı ve önizleme.

    Karar insana aittir: önizlemedeki aynı-yaprak çiftleri ile farklı-yaprak çiftlerinin hangi
    kosinüs aralığında ayrıştığına bakıp eşik seçin.
    """
    kayitlar = [{"yol": y, "sinif": y.relative_to(kaynak).parts[0]} for y in kaynak_goruntuleri(kaynak)]
    gomme = _benzerlik.gommeleri_hesapla([k["yol"] for k in kayitlar])
    siniflar = np.array([k["sinif"] for k in kayitlar])
    benzerlik = gomme @ gomme.T
    ust = np.triu_indices(len(kayitlar), 1)
    ayni = siniflar[ust[0]] == siniflar[ust[1]]
    degerler = benzerlik[ust][ayni]
    ilk, ikinci = ust[0][ayni], ust[1][ayni]

    esikler = [0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]
    tablo = []
    for esik in esikler:
        secim = degerler >= esik
        kume = _BirlesikKume(len(kayitlar))
        for a, c in zip(ilk[secim], ikinci[secim]):
            kume.birlestir(int(a), int(c))
        boyutlar = Counter(kume.bul(i) for i in range(len(kayitlar)))
        tablo.append({"esik": esik, "ayni_sinif_cift_sayisi": int(secim.sum()),
                      "birlesen_grup_sayisi": sum(1 for v in boyutlar.values() if v > 1),
                      "en_buyuk_grup": max(boyutlar.values())})

    rng = random.Random(7)
    bantlar = [(0.98, 1.01), (0.95, 0.98), (0.92, 0.95), (0.90, 0.92), (0.88, 0.90), (0.85, 0.88)]
    secilen = []
    for alt, ust_sinir in bantlar:
        adaylar = [i for i, v in enumerate(degerler) if alt <= v < ust_sinir]
        for i in rng.sample(adaylar, min(2, len(adaylar))):
            secilen.append((float(degerler[i]), kayitlar[ilk[i]]["yol"], kayitlar[ikinci[i]]["yol"]))
    kutu, baslik = 170, 18
    sayfa = Image.new("RGB", (kutu * 2 + 30, max(60, (kutu + baslik + 6) * len(secilen))), "white")
    cizim = ImageDraw.Draw(sayfa)
    for sira, (deger, yol_a, yol_b) in enumerate(secilen):
        y = sira * (kutu + baslik + 6)
        cizim.text((5, y + 2), f"cos {deger:.3f}  ({yol_a.parent.name})", fill="black")
        for kol, yol in enumerate((yol_a, yol_b)):
            with Image.open(yol) as g:
                g.draft("RGB", (kutu * 2, kutu * 2))
                kucuk = ImageOps.contain(g.convert("RGB"), (kutu, kutu))
            sayfa.paste(kucuk, (kol * (kutu + 10) + 5, y + baslik))

    return {
        "plant_id": plant_id, "kaynak_klasor": _goreli_yol(kaynak),
        "olusturulma_zamani": datetime.now().isoformat(timespec="seconds"),
        "ayni_sinif_cift_sayisi": int(len(degerler)),
        "kosinus_yuzdelikleri": {f"p{q}": round(float(np.percentile(degerler, q)), 4)
                                 for q in (50, 90, 99, 99.9, 99.99)},
        "esik_tablosu": tablo,
        "nasil_okunur": ("Önizleme sayfasında yüksek kosinüslü bantlardan örnek çiftler var. Aynı yaprak çiftlerinin "
                         "bittiği, farklı yaprakların başladığı aralığın hemen üstünü eşik seçin. 'en_buyuk_grup' "
                         "değeri hızla büyüyorsa eşik fazla gevşektir."),
    }, sayfa


def _proje_goreli(yol: Path) -> str:
    """CSV'ye yazılacak yol: proje köküne göre, / ayracıyla (proje taşınsa da çalışır)."""
    return yol.resolve().relative_to(PROJE_KOKU).as_posix()


def _islenmis_yol(plant_id: str, ad: str) -> Path:
    return PROJE_KOKU / "veri" / "islenmis" / plant_id / ad


def _bagimsiz_sizinti_kontrolu(satirlar: list[dict]) -> dict:
    """CSV'deki gruplara güvenmeden görüntüleri yeniden hash'ler; bölümler arası yakın çiftleri sayar."""
    df = pd.DataFrame(satirlar)
    kontroller = {}
    gomme_esigi = ESIKLER["embedding"] or None
    for ad, (dh, ph, ge) in {
            "bolme_esigi": (ESIKLER["dhash"], ESIKLER["phash"], gomme_esigi),
            "daha_gevsek_bilgi": (ESIKLER["dhash"] + 2, ESIKLER["phash"] + 4,
                                  (gomme_esigi - 0.04) if gomme_esigi else None)}.items():
        ciftler = _benzerlik.bolumler_arasi_yakin_ciftler(
            df, "_mutlak_yol", "yeni_veri_bolumu", "benzerlik_grubu", "sinif_indeksi", dh, ph, ge)
        ayni = ciftler[ciftler["sinif_a"] == ciftler["sinif_b"]]
        ozet = _benzerlik.yakin_cift_ozeti(ayni, len(df), "test")
        kontroller[ad] = {"dhash_esigi": dh, "phash_esigi": ph, "embedding_esigi": ge,
                          "ayni_sinifli_yakin_cift": int(len(ayni)),
                          "farkli_sinifli_yakin_cift": int(len(ciftler) - len(ayni)),
                          "test_goruntusu_etkilenen": ozet.get("test_goruntusu_etkilenen", 0)}
    return kontroller


def bolunmeyi_disa_aktar(plant_id: str, kaynak: Path, haric_siniflar: set[str], dry_run: bool,
                         suffix: str = "", celismeleri_cikar: bool = False) -> dict:
    """Bölme taslağını mevcut dosyaların üstüne yazmadan ortak CSV'ye aktarır.

    Yazmadan önce görüntüler yeniden hash'lenerek bağımsız sızıntı kontrolü yapılır; bölme eşiğinde
    aynı sınıftan bölümler arası yakın çift kalırsa dışa aktarma reddedilir.
    """
    hedef = _islenmis_yol(plant_id, f"{plant_id}_grup_tabanli_bolumler{suffix}.csv")
    sinif_bilgisi_yolu = _islenmis_yol(plant_id, f"{plant_id}_sinif_bilgileri.json")
    if not sinif_bilgisi_yolu.is_file():
        raise FileNotFoundError(f"Sınıf bilgisi bulunamadı: {sinif_bilgisi_yolu}")
    if hedef.exists() and not dry_run:
        raise FileExistsError(
            f"Mevcut bölünme CSV'sinin üstüne yazılmaz: {hedef}. Yeni bir bölme için --suffix _v2 gibi bir ad verin.")

    sinif_bilgisi = json.loads(sinif_bilgisi_yolu.read_text(encoding="utf-8"))
    sinif_indeksleri = sinif_bilgisi["sinif_indeksleri"]
    turkce_adlar = sinif_bilgisi["turkce_sinif_adlari"]
    kayitlar = _uyumlu_alt_kume(kaynak, haric_siniflar)
    benzerlik = benzer_goruntuleri_bul(plant_id, kaynak)
    cikarilanlar: list[str] = []
    if celismeleri_cikar:
        # Aynı nesne iki farklı sınıfta görünüyorsa hangi etiketin doğru olduğu bilinemez: ikisi de çıkarılır.
        celisenler = {d for cift in benzerlik["farkli_sinif_etiketli_yakin_ciftler"]
                      for d in (cift["ilk_dosya_yolu"], cift["ikinci_dosya_yolu"])}
        cikarilanlar = sorted(g for g in (_goreli_yol(k["dosya_yolu"]) for k in kayitlar) if g in celisenler)
        kayitlar = [k for k in kayitlar if _goreli_yol(k["dosya_yolu"]) not in celisenler]
    grup_yolu = {dosya: grup["benzerlik_grubu"]
                  for grup in benzerlik["benzerlik_gruplari"] for dosya in grup["dosyalar"]}
    gruplar: dict[str, dict[str, list[dict]]] = {}
    for kayit in kayitlar:
        goreli = _goreli_yol(kayit["dosya_yolu"])
        grup = grup_yolu.get(goreli, f"sha256_{_sha256_hesapla(kayit['dosya_yolu'])}")
        gruplar.setdefault(kayit["sinif"], {}).setdefault(grup, []).append(kayit)
    duz_gruplar = {sinif: [{"grup": ad, "kayitlar": uyeler} for ad, uyeler in sinif_gruplari.items()]
                    for sinif, sinif_gruplari in gruplar.items()}
    _grup_genisligini_kontrol_et(duz_gruplar)
    atamalar = _gruplari_bol(duz_gruplar)

    satirlar = []
    for sinif, sinif_gruplari in sorted(duz_gruplar.items()):
        sinif_kimligi = _sinif_kimligi(sinif)
        if sinif_kimligi not in sinif_indeksleri or sinif_kimligi not in turkce_adlar:
            raise ValueError(f"Sınıf bilgisi eşleşmiyor: kaynak sınıf '{sinif}' -> '{sinif_kimligi}'")
        for grup in sinif_gruplari:
            for kayit in grup["kayitlar"]:
                satirlar.append({
                    "dosya_yolu": _proje_goreli(kayit["dosya_yolu"]),
                    "sinif": sinif_kimligi,
                    "turkce_sinif": turkce_adlar[sinif_kimligi],
                    "sinif_indeksi": sinif_indeksleri[sinif_kimligi],
                    "benzerlik_grubu": grup["grup"],
                    "eski_veri_bolumu": "kaynakta_bolum_yok",
                    "yeni_veri_bolumu": atamalar[grup["grup"]],
                    "_mutlak_yol": str(kayit["dosya_yolu"].resolve()),
                })
    satirlar.sort(key=lambda satir: (satir["yeni_veri_bolumu"], satir["sinif_indeksi"], satir["dosya_yolu"]))
    bolum_sayilari = Counter(satir["yeni_veri_bolumu"] for satir in satirlar)

    sinif_bolum = {}
    for satir in satirlar:
        sinif_bolum.setdefault(satir["sinif"], Counter())[satir["yeni_veri_bolumu"]] += 1
    sinif_bolum_ozeti = [{"sinif": ad, "egitim": c["egitim"], "dogrulama": c["dogrulama"], "test": c["test"],
                          "toplam": sum(c.values())} for ad, c in sorted(sinif_bolum.items())]

    bagimsiz = _bagimsiz_sizinti_kontrolu(satirlar)
    kalan = bagimsiz["bolme_esigi"]["ayni_sinifli_yakin_cift"]
    if kalan:
        raise ValueError(f"Bağımsız kontrol: bölme eşiğinde bölümler arası {kalan} yakın çift kaldı; "
                         "dışa aktarma reddedildi (gruplama ile kontrol çelişiyor).")

    if not dry_run:
        hedef.parent.mkdir(parents=True, exist_ok=True)
        with hedef.open("w", newline="", encoding="utf-8-sig") as dosya:
            alanlar = ["dosya_yolu", "sinif", "turkce_sinif", "sinif_indeksi", "benzerlik_grubu",
                       "eski_veri_bolumu", "yeni_veri_bolumu"]
            yazici = csv.DictWriter(dosya, fieldnames=alanlar, extrasaction="ignore")
            yazici.writeheader()
            yazici.writerows(satirlar)

    return {
        "plant_id": plant_id,
        "secim_kriterleri": {**suzgec_ozeti(),
                               "haric_siniflar": sorted(haric_siniflar)},
        "benzerlik_esikleri": {"dhash": ESIKLER["dhash"], "phash": ESIKLER["phash"],
                               "embedding_kosinus": ESIKLER["embedding"],
                               "yalniz_ayni_sinif_birlestirilir": True},
        "toplam_satir_sayisi": len(satirlar),
        "benzerlik_grubu_sayisi": len({s["benzerlik_grubu"] for s in satirlar}),
        "bolum_sayilari": dict(sorted(bolum_sayilari.items())),
        "sinif_bolum_ozeti": sinif_bolum_ozeti,
        "bagimsiz_sizinti_kontrolu": bagimsiz,
        "farkli_sinif_etiketli_yakin_cift_sayisi": benzerlik["farkli_sinif_etiketli_yakin_cift_sayisi"],
        "etiket_celiskisi_nedeniyle_cikarilan_goruntu_sayisi": len(cikarilanlar),
        "etiket_celiskisi_nedeniyle_cikarilanlar": cikarilanlar,
        "bolunme_csv_yolu": _goreli_yol(hedef),
        "dry_run": dry_run,
    }


def dis_dogrulama_disa_aktar(plant_id: str, kaynak: Path, haric_siniflar: set[str], dry_run: bool,
                             suffix: str = "", ana_suffix: str = "") -> dict:
    """Ana bölmede OLMAYAN (örn. farklı biçim/boyut/kaynak) görüntülerden dış doğrulama CSV'si üretir.

    Bu küme model/eşik seçiminde kullanılmaz; yalnızca raporlanır. Ana bölmedeki dosyalarla birebir
    aynı içerikli görüntüler çıkarılır; yakın (benzer) olanlar değerlendirme sırasında ayrıca işaretlenir.
    """
    ana_csv = _islenmis_yol(plant_id, f"{plant_id}_grup_tabanli_bolumler{ana_suffix}.csv")
    hedef = _islenmis_yol(plant_id, f"{plant_id}_dis_dogrulama{suffix}.csv")
    sinif_bilgisi_yolu = _islenmis_yol(plant_id, f"{plant_id}_sinif_bilgileri.json")
    for gerekli in (ana_csv, sinif_bilgisi_yolu):
        if not gerekli.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {gerekli}")
    if hedef.exists() and not dry_run:
        raise FileExistsError(f"Mevcut dış doğrulama CSV'sinin üstüne yazılmaz: {hedef}")

    from src.datasets import yolu_coz

    def _coz(deger: str) -> Path:  # göreli yollar BU aracın proje köküne göre; taşınmış mutlak yollar yolu_coz ile
        yol = Path(str(deger))
        if not yol.is_absolute():
            return PROJE_KOKU / yol
        return yol if yol.exists() else Path(yolu_coz(deger))

    ana = pd.read_csv(ana_csv, encoding="utf-8-sig")
    ana_yollar = {str(_coz(y).resolve()) for y in ana["dosya_yolu"]}
    ana_sha = {_sha256_hesapla(Path(y)) for y in ana_yollar}

    bilgi = json.loads(sinif_bilgisi_yolu.read_text(encoding="utf-8"))
    indeksler, turkce = bilgi["sinif_indeksleri"], bilgi["turkce_sinif_adlari"]
    satirlar, atlanan = [], Counter()
    gorulen_sha: set[str] = set()
    for klasor in _sinif_klasorleri(kaynak):
        kimlik = _sinif_kimligi(klasor.name)
        if klasor.name in haric_siniflar or kimlik not in indeksler:
            atlanan[f"sinif_modelde_yok:{klasor.name}"] += len(goruntu_dosyalari(klasor))
            continue
        for yol in goruntu_dosyalari(klasor):
            if str(yol.resolve()) in ana_yollar:
                continue
            sha = _sha256_hesapla(yol)
            if sha in ana_sha:
                atlanan["ana_bolmeyle_birebir_ayni"] += 1
                continue
            if sha in gorulen_sha:
                atlanan["dis_kume_icinde_birebir_tekrar"] += 1
                continue
            gorulen_sha.add(sha)
            neden = ("ana kümenin süzgecine uymuyor (dosya türü/boyut)"
                     if suzgec_aktif_mi() and not suzgece_uyuyor_mu(yol) else "ana bölmede yok")
            satirlar.append({"dosya_yolu": _proje_goreli(yol), "sinif": kimlik, "turkce_sinif": turkce[kimlik],
                             "sinif_indeksi": indeksler[kimlik], "benzerlik_grubu": f"sha256_{sha}",
                             "kaynak_notu": neden})
    if not satirlar:
        raise ValueError("Dış doğrulama için uygun görüntü bulunamadı.")
    sinif_sayilari = Counter(s["turkce_sinif"] for s in satirlar)
    en_buyuk = max(sinif_sayilari.values()) / len(satirlar)
    uyarilar = []
    if en_buyuk > 0.8:
        baskin = max(sinif_sayilari, key=sinif_sayilari.get)
        uyarilar.append(f"Küme dengesiz: görüntülerin %{en_buyuk * 100:.0f}'i '{baskin}'. Genel doğruluk "
                        "yanıltıcı olur; hastalık sınıfları için bu küme yetersizdir (sınıf bazlı sonuçlara bakın).")
    eksik_siniflar = [turkce[k] for k in indeksler if turkce[k] not in sinif_sayilari]
    if eksik_siniflar:
        uyarilar.append(f"Dış kümede hiç örneği olmayan sınıflar: {eksik_siniflar}")

    if not dry_run:
        hedef.parent.mkdir(parents=True, exist_ok=True)
        with hedef.open("w", newline="", encoding="utf-8-sig") as dosya:
            yazici = csv.DictWriter(dosya, fieldnames=list(satirlar[0]))
            yazici.writeheader()
            yazici.writerows(satirlar)
    return {
        "plant_id": plant_id, "toplam_goruntu_sayisi": len(satirlar),
        "sinif_dagilimi": dict(sinif_sayilari), "atlananlar": dict(atlanan), "uyarilar": uyarilar,
        "ana_bolme_csv": _goreli_yol(ana_csv), "dis_dogrulama_csv": _goreli_yol(hedef), "dry_run": dry_run,
    }


def argumanlari_oku() -> argparse.Namespace:
    ayrisici = argparse.ArgumentParser(description="Yeni bitki verisi hazırlama aracı")
    ayrisici.add_argument("--plant", default=None, help="Bitki kimliği (örn. narenciye); --config verilirse YAML'dan alınır")
    ayrisici.add_argument("--config", default=None,
                          help="Bitki YAML'ı (örn. configs/domates.yaml). İçindeki 'hazirlik' bölümü varsayılan "
                               "ayarları verir; komuttaki seçenekler YAML'ın üzerine geçer.")
    ayrisici.add_argument("--step", choices=["inventory", "validate", "exact-duplicates", "similarity", "similarity-preview", "class-preview", "class-style", "compatible-preview", "split-plan", "export-split", "export-external", "embedding-calibration", "shortcut-check"], default="inventory")
    ayrisici.add_argument("--source", help="Ham veri klasörü; verilmezse veri/ham/<bitki>")
    ayrisici.add_argument("--exclude-class", action="append", default=None, help="Aday alt kümeden çıkarılacak sınıf")
    ayrisici.add_argument("--dry-run", action="store_true", help="Rapor dosyası yazmadan sonucu göster")
    ayrisici.add_argument("--dhash-threshold", type=int, default=None,
                          help="Benzerlik gruplama dHash eşiği (varsayılan 8; 4 aynı nesnenin tekrarlarını kaçırır)")
    ayrisici.add_argument("--phash-threshold", type=int, default=None,
                          help="Benzerlik gruplama pHash eşiği (varsayılan 12)")
    ayrisici.add_argument("--extensions", nargs="+", metavar="UZANTI", default=None,
                          help="Yalnızca bu dosya türleri bölmeye alınır (örn. .jpg .png). Verilmezse hepsi.")
    ayrisici.add_argument("--exact-size", default=None, metavar="GENxYUK",
                          help="Yalnızca tam bu boyuttaki görüntüler (örn. 256x256). Verilmezse kısıt yok.")
    ayrisici.add_argument("--min-edge", type=int, default=None, metavar="PIKSEL",
                          help="En kısa kenarı bundan küçük görüntüleri dışarıda bırakır. Verilmezse kısıt yok.")
    ayrisici.add_argument("--embedding-threshold", type=float, default=None,
                          help="Gömme kosinüs eşiği. Veri setine bağlıdır; önce --step embedding-calibration ile kalibre edin "
                               "(varsayılan 0 = kapalı, yalnız hash)")
    ayrisici.add_argument("--class-prefix", default=None,
                          help="Ham klasörde birden fazla bitki varsa yalnızca bu önekle başlayan sınıf klasörleri "
                               "okunur (örn. tomato__). Sınıf kimliğinden önek atılır.")
    ayrisici.add_argument("--exclude-label-conflicts", action="store_true",
                          help="export-split: aynı nesnenin farklı sınıflarda göründüğü (etiket çelişkisi) görüntüleri çıkar")
    ayrisici.add_argument("--suffix", default=None, help="Çıktı CSV adına eklenir (örn. _v2); mevcut dosya ezilmez")
    ayrisici.add_argument("--main-suffix", default=None,
                          help="export-external: karşılaştırılacak ana bölme CSV'sinin eki (örn. _v2)")
    return ayrisici.parse_args()


def ayarlari_coz(args) -> tuple[argparse.Namespace, dict]:
    """Komut satırı ve YAML'daki `hazirlik` bölümünü birleştirir. Öncelik: komut > YAML > varsayılan.

    Döndürür: (çözülmüş ayarlar, her ayarın nereden geldiği: 'komut' | 'YAML' | 'varsayılan').
    """
    h: dict = {}
    plant = args.plant
    if args.config:
        from src import config as cfg_modulu
        try:
            cfg = cfg_modulu.yukle(args.config)
        except Exception as hata:  # noqa: BLE001 - kullanıcıya açık mesaj
            raise SystemExit(f"HATA: {args.config} okunamadı: {hata}")
        if args.plant and args.plant != cfg.plant_id:
            raise SystemExit(f"HATA: --plant ({args.plant}) ile YAML'daki plant_id ({cfg.plant_id}) farklı.")
        plant = cfg.plant_id
        h = dict(cfg.hazirlik or {})
    if not plant:
        raise SystemExit("HATA: --plant veya --config verilmeli.")
    if not re.fullmatch(r"[a-z0-9_]+", plant):
        raise SystemExit("HATA: --plant yalnızca küçük harf, rakam ve alt çizgi içerebilir.")
    benzerlik = h.get("similarity") or {}
    kaynaklar: dict = {}

    def sec(ad, cli, yaml_degeri, varsayilan):
        if cli is not None:
            kaynaklar[ad] = "komut"
            return cli
        if yaml_degeri is not None:
            kaynaklar[ad] = "YAML"
            return yaml_degeri
        kaynaklar[ad] = "varsayılan"
        return varsayilan

    external = args.step == "export-external"
    r = argparse.Namespace(
        plant=plant, step=args.step, dry_run=args.dry_run,
        source=sec("source", args.source, h.get("source"), None),
        class_prefix=sec("class_prefix", args.class_prefix, h.get("class_prefix"), ""),
        extensions=sec("extensions", args.extensions, h.get("extensions"), None),
        exact_size=sec("exact_size", args.exact_size, h.get("exact_size"), None),
        min_edge=sec("min_edge", args.min_edge, h.get("min_edge"), 0),
        exclude_class=sec("exclude_class", args.exclude_class, h.get("exclude_classes"), []),
        dhash_threshold=sec("dhash", args.dhash_threshold, benzerlik.get("dhash"), GEVSEK_DHASH),
        phash_threshold=sec("phash", args.phash_threshold, benzerlik.get("phash"), GEVSEK_PHASH),
        embedding_threshold=sec("embedding", args.embedding_threshold, benzerlik.get("embedding"),
                                _benzerlik.VARSAYILAN_EMBEDDING_ESIGI),
        exclude_label_conflicts=sec("exclude_label_conflicts", True if args.exclude_label_conflicts else None,
                                    h.get("exclude_label_conflicts"), False),
        suffix=sec("suffix", args.suffix, h.get("external_suffix" if external else "split_suffix"), ""),
        main_suffix=sec("main_suffix", args.main_suffix, h.get("split_suffix") if external else None, ""),
    )
    return r, kaynaklar


def ayar_ozeti(r: argparse.Namespace, kaynaklar: dict) -> str:
    """Hangi ayarın nereden geldiğini gösteren tek satır (süslü parantez içermez)."""
    gosterilecek = {"source": r.source, "class_prefix": r.class_prefix or "-", "dhash": r.dhash_threshold,
                    "phash": r.phash_threshold, "embedding": r.embedding_threshold,
                    "exclude_label_conflicts": r.exclude_label_conflicts, "suffix": r.suffix or "-"}
    return "Kullanılan ayarlar (kaynak): " + " | ".join(
        f"{ad}={deger} ({kaynaklar[ad]})" for ad, deger in gosterilecek.items())


def main() -> None:
    args, kaynaklar = ayarlari_coz(argumanlari_oku())
    print(ayar_ozeti(args, kaynaklar))

    ESIKLER["dhash"], ESIKLER["phash"] = args.dhash_threshold, args.phash_threshold
    ESIKLER["embedding"] = args.embedding_threshold
    SINIF_ONEKI["deger"] = args.class_prefix
    SURUZGEC["uzantilar"] = ({e.lower() if e.startswith(".") else "." + e.lower() for e in args.extensions}
                              if args.extensions else None)
    if args.exact_size:
        try:
            genislik, yukseklik = (int(x) for x in args.exact_size.lower().split("x"))
        except ValueError:
            raise SystemExit("HATA: --exact-size GENxYUK biçiminde olmalı (örn. 256x256).")
        SURUZGEC["tam_boyut"] = (genislik, yukseklik)
    else:
        SURUZGEC["tam_boyut"] = None
    SURUZGEC["en_kucuk_kenar"] = args.min_edge
    kaynak = (PROJE_KOKU / args.source) if args.source else PROJE_KOKU / "veri" / "ham" / args.plant
    kaynak = kaynak.resolve()
    if not kaynak.is_dir():
        raise SystemExit(f"HATA: Ham veri klasörü bulunamadı: {kaynak}")

    if args.step == "inventory":
        sonuc = envanter_olustur(args.plant, kaynak)
        rapor_adi = "01_envanter.json"
    elif args.step == "validate":
        sonuc = goruntu_dogrula(args.plant, kaynak)
        rapor_adi = "02_goruntu_dogrulama.json"
    elif args.step == "exact-duplicates":
        sonuc = birebir_kopyalari_bul(args.plant, kaynak)
        rapor_adi = "03_sha256_birebir_kopyalar.json"
    elif args.step == "similarity":
        sonuc = benzer_goruntuleri_bul(args.plant, kaynak)
        rapor_adi = "04_algisal_benzerlikler.json"
    elif args.step == "similarity-preview":
        sonuc, onizleme = benzerlik_onizlemesi_olustur(args.plant, kaynak)
        onizleme_yolu = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama" / "05_benzerlik_gruplari_onizleme.jpg"
        rapor_adi = "05_benzerlik_gruplari.json"
    elif args.step == "class-preview":
        sonuc, onizleme = sinif_ornekleri_onizlemesi_olustur(args.plant, kaynak)
        onizleme_yolu = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama" / "06_sinif_ornekleri_onizleme.jpg"
        rapor_adi = "06_sinif_ornekleri.json"
    elif args.step == "class-style":
        sonuc = sinif_stil_dagilimi(args.plant, kaynak)
        rapor_adi = "07_sinif_stil_dagilimi.json"
    elif args.step == "compatible-preview":
        sonuc, onizleme = uyumlu_alt_kume_onizlemesi(args.plant, kaynak, set(args.exclude_class))
        onizleme_yolu = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama" / "08_uyumlu_alt_kume_onizleme.jpg"
        rapor_adi = "08_uyumlu_alt_kume.json"
    elif args.step == "split-plan":
        sonuc = bolunme_taslagi(args.plant, kaynak, set(args.exclude_class))
        rapor_adi = "09_bolunme_taslagi.json"
    elif args.step == "shortcut-check":
        from src import kisayol
        yollar = kaynak_goruntuleri(kaynak)
        etiketler = [_sinif_kimligi(y.relative_to(kaynak).parts[0]) for y in yollar]
        sonuc = kisayol.kisayol_testi(yollar, etiketler)
        sonuc["not"] = ("Ham klasörden çalıştı: benzerlik grupları kullanılmadı; aynı yaprağın tekrar çekimleri "
                        "sonucu hafifçe şişirebilir.")
        kisayol.ozeti_yazdir(sonuc)
        if not args.dry_run:
            hedef = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama"
            json_yolu, csv_yolu = kisayol.rapor_yaz(sonuc, hedef, "13")
            print(f"\nRapor yazıldı: {json_yolu.relative_to(PROJE_KOKU)}\nÇift tablosu: {csv_yolu.relative_to(PROJE_KOKU)}")
        else:
            sonuc.pop("_cift_tablosu", None)
            print("\nDRY-RUN: Hiçbir dosya yazılmadı.")
        return
    elif args.step == "embedding-calibration":
        sonuc, onizleme = gomme_kalibrasyonu(args.plant, kaynak)
        onizleme_yolu = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama" / "12_gomme_kalibrasyonu_onizleme.jpg"
        rapor_adi = "12_gomme_kalibrasyonu.json"
    elif args.step == "export-external":
        sonuc = dis_dogrulama_disa_aktar(args.plant, kaynak, set(args.exclude_class), args.dry_run,
                                         args.suffix, args.main_suffix)
        rapor_adi = f"11_dis_dogrulama_disa_aktarma{args.suffix}.json"
    else:
        sonuc = bolunmeyi_disa_aktar(args.plant, kaynak, set(args.exclude_class), args.dry_run, args.suffix,
                                     args.exclude_label_conflicts)
        rapor_adi = f"10_bolunme_disa_aktarma{args.suffix}.json"

    print(json.dumps(sonuc, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("\nDRY-RUN: Hiçbir dosya yazılmadı.")
        return

    rapor = PROJE_KOKU / "raporlar" / args.plant / "veri_hazirlama" / rapor_adi
    rapor.parent.mkdir(parents=True, exist_ok=True)
    rapor.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.step in {"similarity-preview", "class-preview", "compatible-preview", "embedding-calibration"}:
        onizleme.save(onizleme_yolu, quality=92)
        print(f"Önizleme yazıldı: {onizleme_yolu.relative_to(PROJE_KOKU)}")
    print(f"\nRapor yazıldı: {rapor.relative_to(PROJE_KOKU)}")


if __name__ == "__main__":
    main()
