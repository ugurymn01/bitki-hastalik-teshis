"""Hazırlık kararlarını bitkinin YAML dosyasına GÜVENLİ biçimde yazar.

YAML'ı baştan yazmak (PyYAML ile) dosyadaki yorumları siler. Bu yüzden yalnızca işaretli bir `hazirlik` bloğu
eklenir/değiştirilir; dosyanın geri kalanı (yorumlar dahil) harfi harfine aynı kalır.

Güvenlik kuralları:
- Yazmadan önce ne değişeceği (fark) gösterilebilir; `uygula=False` hiçbir şey yazmaz.
- Yeni dosya içeriği bellekte YAML olarak okunup doğrulanır; geçersizse hiçbir şey yazılmaz.
- İşaretsiz, elle yazılmış bir `hazirlik:` anahtarı varsa üzerine yazılmaz (hata verir).
"""
from __future__ import annotations

import difflib
import os
import re
from pathlib import Path

import yaml

from src.config import hazirlik_dogrula
from src.hatalar import YapilandirmaHatasi

BASLANGIC = "# >>> hazirlik (defter tarafından yönetilir; elle değiştirmek serbest) >>>"
BITIS = "# <<< hazirlik <<<"


def blok_olustur(ayarlar: dict) -> str:
    ayarlar = hazirlik_dogrula(ayarlar)
    govde = yaml.safe_dump({"hazirlik": ayarlar}, allow_unicode=True, sort_keys=False, default_flow_style=False)
    return f"{BASLANGIC}\n{govde}{BITIS}\n"


def hazirlik_yaz(yaml_yolu: str | Path, ayarlar: dict, uygula: bool = False) -> dict:
    """Bloğu ekler veya değiştirir. Döndürür: {'degisti', 'fark', 'yazildi', 'yeni_metin'}.

    uygula=False (varsayılan): yalnızca farkı hesaplar, dosyaya YAZMAZ.
    """
    yol = Path(yaml_yolu)
    eski = yol.read_text(encoding="utf-8")
    yeni_blok = blok_olustur(ayarlar)

    baslangic_var, bitis_var = BASLANGIC in eski, BITIS in eski
    if baslangic_var != bitis_var:
        raise YapilandirmaHatasi(f"{yol.name}: hazirlik bloğunun işaretlerinden yalnızca biri var; dosya elle bozulmuş.")
    if baslangic_var:
        i = eski.index(BASLANGIC)
        j = eski.index(BITIS) + len(BITIS)
        yeni = eski[:i] + yeni_blok.rstrip("\n") + eski[j:]
    else:
        if re.search(r"^hazirlik\s*:", eski, flags=re.M):
            raise YapilandirmaHatasi(
                f"{yol.name} içinde işaretsiz, elle yazılmış bir 'hazirlik:' bölümü var; üzerine yazılmadı. "
                "Silin ya da bloğu işaretlerle sarın:\n" + BASLANGIC + "\n...\n" + BITIS)
        yeni = eski.rstrip("\n") + "\n\n" + yeni_blok

    # Yeni içeriği doğrula: geçerli YAML olmalı ve yazılan ayarlarla birebir uyuşmalı.
    okunan = yaml.safe_load(yeni)
    if okunan.get("hazirlik") != hazirlik_dogrula(ayarlar):
        raise YapilandirmaHatasi("Yazılacak hazirlik bloğu doğrulanamadı; hiçbir şey yazılmadı.")
    eski_okunan = yaml.safe_load(eski)
    for anahtar, deger in eski_okunan.items():
        if anahtar != "hazirlik" and okunan.get(anahtar) != deger:
            raise YapilandirmaHatasi(f"Beklenmeyen değişiklik ('{anahtar}'); hiçbir şey yazılmadı.")

    fark = "".join(difflib.unified_diff(eski.splitlines(True), yeni.splitlines(True),
                                        fromfile=f"{yol.name} (şimdiki)", tofile=f"{yol.name} (yeni)"))
    sonuc = {"degisti": eski != yeni, "fark": fark, "yazildi": False, "yeni_metin": yeni}
    if uygula and eski != yeni:
        gecici = yol.with_suffix(yol.suffix + ".tmp")
        gecici.write_text(yeni, encoding="utf-8")
        os.replace(gecici, yol)
        sonuc["yazildi"] = True
    return sonuc
