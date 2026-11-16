"""Ortak hata sınıfları ve CUDA hatalarını anlaşılır hale getiren yardımcılar."""
from __future__ import annotations

import sys
from contextlib import contextmanager


class ProjeHatasi(Exception):
    """Bu projeye özgü bütün hataların ortak atası."""


class YapilandirmaHatasi(ProjeHatasi, ValueError):
    """YAML ayar dosyası eksik veya geçersiz."""


class VeriGuvenligiHatasi(ProjeHatasi, ValueError):
    """Veri bölümleri güvenli değil (sızıntı, bozuk etiket, eksik dosya vb.)."""


class EgitimHatasi(ProjeHatasi, RuntimeError):
    """Eğitim veya değerlendirme sırasında oluşan hata."""


class KayitDefteriHatasi(ProjeHatasi):
    """model_registry.json okuma/yazma veya sorgulama hatası."""


class RouterHazirDegilHatasi(ProjeHatasi):
    """Bitki türü yönlendiricisi henüz kullanıma hazır değil."""


def konsolu_utf8_yap() -> None:
    """Windows konsolunda Türkçe karakterlerin bozulmasını önler."""
    for akis in (sys.stdout, sys.stderr):
        try:
            akis.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


@contextmanager
def cuda_korumasi(islem: str = "işlem"):
    """CUDA kaynaklı RuntimeError'ları anlaşılır Türkçe mesajlara çevirir."""
    try:
        yield
    except ProjeHatasi:
        raise
    except RuntimeError as hata:
        mesaj = str(hata)
        kucuk = mesaj.lower()
        if "out of memory" in kucuk:
            raise EgitimHatasi(
                f"{islem}: GPU belleği yetersiz. YAML'da batch_size değerini düşürün "
                f"veya başka GPU işlemlerini kapatın.\nAyrıntı: {mesaj}"
            ) from hata
        if any(anahtar in kucuk for anahtar in ("device-side assert", "cuda", "cudnn", "cublas")):
            raise EgitimHatasi(
                f"{islem}: CUDA hatası. En sık neden etiketlerin 0 ile sınıf_sayısı-1 "
                f"aralığı dışında olması veya model çıktı boyutunun sınıf sayısıyla "
                f"uyuşmamasıdır. Bu hatadan sonra CUDA durumu bozulur; Python işlemini "
                f"(Jupyter ise kernel'i) yeniden başlatıp tekrar deneyin.\nAyrıntı: {mesaj}"
            ) from hata
        raise
