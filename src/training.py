"""İki aşamalı eğitim: (1) yalnızca sınıflandırıcı, (2) layer4 + sınıflandırıcı ince ayarı.

Test kümesi bu modülde HİÇ kullanılmaz. Model seçimi ve güven eşiği yalnızca doğrulama
kümesinden yapılır; test yalnızca ayrı `evaluate` komutuyla çalıştırılır.
"""
from __future__ import annotations

import hashlib
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src import evaluation, registry, reporting
from src.config import Yapilandirma, deneysel_sinif_indeksleri, sinif_bilgisi_yukle
from src.datasets import (bolum_tablosu, bolum_tablosunu_yukle, dataloader_olustur, etiketleri_coz,
                          veri_dogrula)
from src.hatalar import EgitimHatasi, YapilandirmaHatasi, cuda_korumasi
from src.models import (asama1_hazirla, asama2_hazirla, cfg_ile_model_olustur, checkpoint_guncelle,
                        checkpoint_kaydet, checkpoint_yukle, cikti_boyutunu_kontrol_et, model_yollari,
                        optimizer_asama1, optimizer_asama2, surum_olustur)
from src.preprocessing import degerlendirme_donusumu, egitim_donusumu, goruntuleri_hazirla


def tohum_ayarla(cfg: Yapilandirma) -> None:
    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.random_seed)
    torch.backends.cudnn.deterministic = cfg.deterministic
    torch.backends.cudnn.benchmark = torch.cuda.is_available() and not cfg.deterministic


def cihaz_sec(tercih: str = "auto") -> torch.device:
    if tercih == "cpu":
        return torch.device("cpu")
    if tercih == "cuda" and not torch.cuda.is_available():
        raise EgitimHatasi("CUDA istendi ama kullanılabilir GPU yok.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bir_epoch_egit(model, loader, kayip_fonksiyonu, optimizer, cihaz, sinif_sayisi: int,
                   cfg: Yapilandirma, olceklendirici) -> tuple[float, float]:
    model.train()
    if cfg.freeze_batchnorm:
        for katman in model.modules():
            if isinstance(katman, nn.BatchNorm2d):
                katman.eval()
    amp = cfg.mixed_precision and cihaz.type == "cuda"
    toplam_kayip, toplam_dogru, toplam_ornek = 0.0, 0, 0

    with cuda_korumasi("Eğitim"):
        for goruntuler, etiketler in loader:
            evaluation.etiketleri_kontrol_et(etiketler, sinif_sayisi)
            goruntuler = goruntuler.to(cihaz, non_blocking=True)
            etiketler = etiketler.to(cihaz, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=cihaz.type, enabled=amp):
                ciktilar = model(goruntuler)
                cikti_boyutunu_kontrol_et(ciktilar, sinif_sayisi, goruntuler.size(0))
                kayip = kayip_fonksiyonu(ciktilar, etiketler)

            olceklendirici.scale(kayip).backward()
            if cfg.grad_clip_norm > 0:
                olceklendirici.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=cfg.grad_clip_norm)
            olceklendirici.step(optimizer)
            olceklendirici.update()

            n = goruntuler.size(0)
            toplam_kayip += float(kayip.detach().cpu()) * n
            toplam_dogru += int((ciktilar.argmax(dim=1) == etiketler).sum().detach().cpu())
            toplam_ornek += n

    if toplam_ornek == 0:
        raise EgitimHatasi("Eğitim bölümü boş; epoch çalıştırılamadı.")
    return toplam_kayip / toplam_ornek, toplam_dogru / toplam_ornek


def _asama_calistir(ad: str, asama_no: int, model, optimizer, scheduler, egitim_loader, dogrulama_loader,
                    kayip_fonksiyonu, epoch_sayisi: int, sabir: int, cihaz, sinif_sayisi: int,
                    cfg: Yapilandirma, kaydet, gecmis: list, log) -> dict | None:
    """Tek bir aşamayı çalıştırır; doğrulama kaybına göre en iyi modeli `kaydet` ile saklar."""
    olceklendirici = torch.amp.GradScaler("cuda", enabled=cfg.mixed_precision and cihaz.type == "cuda")
    en_iyi = None
    iyilesmeyen = 0
    baslangic = time.time()

    for epoch in range(1, epoch_sayisi + 1):
        t0 = time.time()
        egitim_kaybi, egitim_dogrulugu = bir_epoch_egit(
            model, egitim_loader, kayip_fonksiyonu, optimizer, cihaz, sinif_sayisi, cfg, olceklendirici)
        sonuc = evaluation.modeli_degerlendir(model, dogrulama_loader, kayip_fonksiyonu, cihaz,
                                              sinif_sayisi, cfg.mixed_precision)
        lr_degerleri = [g["lr"] for g in optimizer.param_groups]
        scheduler.step(sonuc.kayip)

        gecmis.append({
            "asama": asama_no, "epoch": epoch,
            "egitim_kaybi": egitim_kaybi, "egitim_dogrulugu": egitim_dogrulugu,
            "dogrulama_kaybi": sonuc.kayip, "dogrulama_dogrulugu": sonuc.dogruluk,
            "ogrenme_orani": "/".join(f"{lr:.6f}" for lr in lr_degerleri),
            "sure_sn": round(time.time() - t0, 1),
        })
        log(f"[{ad}] Epoch {epoch:02d}/{epoch_sayisi} | Eğitim kaybı: {egitim_kaybi:.4f} | "
            f"Eğitim doğruluğu: %{100 * egitim_dogrulugu:.2f} | Doğrulama kaybı: {sonuc.kayip:.4f} | "
            f"Doğrulama doğruluğu: %{100 * sonuc.dogruluk:.2f} | "
            f"LR: {'/'.join(f'{lr:.6f}' for lr in lr_degerleri)} | Süre: {time.time() - t0:.1f} sn")

        if not np.isfinite(sonuc.kayip):
            raise EgitimHatasi(f"[{ad}] Doğrulama kaybı geçersiz (NaN/Inf). Öğrenme oranlarını düşürün.")
        if en_iyi is None or sonuc.kayip < en_iyi["dogrulama_kaybi"]:
            en_iyi = {"epoch": epoch, "dogrulama_kaybi": sonuc.kayip, "dogrulama_dogrulugu": sonuc.dogruluk}
            iyilesmeyen = 0
            kaydet(model, epoch, sonuc.kayip, sonuc.dogruluk)
            log("  → Yeni en iyi model kaydedildi.")
        else:
            iyilesmeyen += 1
            log(f"  → İyileşme yok: {iyilesmeyen}/{sabir}")
            if iyilesmeyen >= sabir:
                log(f"[{ad}] Erken durduruldu.")
                break
    log(f"[{ad}] Süre: {(time.time() - baslangic) / 60:.2f} dakika")
    return en_iyi


def _kayip_fonksiyonu(cfg: Yapilandirma, agirliklar: np.ndarray, cihaz) -> nn.Module:
    if cfg.use_class_weights:
        return nn.CrossEntropyLoss(weight=torch.tensor(agirliklar, dtype=torch.float32, device=cihaz))
    return nn.CrossEntropyLoss()


def veri_hazirla_ve_dogrula(cfg: Yapilandirma, siniflar, rapor_klasoru: Path | None, dosya_kontrolu: bool = True,
                            log=print):
    """Tabloyu yükler, etiketleri çözer, güvenlik kontrollerini çalıştırır, veri raporlarını yazar."""
    tablo = bolum_tablosunu_yukle(cfg, log=log)
    tablo = etiketleri_coz(tablo, cfg, siniflar)
    dogrulama = veri_dogrula(tablo, cfg, siniflar.sayi, dosyalari_kontrol_et=dosya_kontrolu)
    agirliklar = np.ones(siniflar.sayi)
    egitim_etiketleri = tablo.loc[tablo[cfg.split_column] == cfg.train_split_name, "_etiket"]
    if len(egitim_etiketleri) and set(range(siniflar.sayi)) <= set(egitim_etiketleri):
        agirliklar = reporting.sinif_agirliklari_hesapla(egitim_etiketleri, siniflar.sayi)
    if rapor_klasoru is not None:
        reporting.veri_raporlarini_yaz(rapor_klasoru, cfg, tablo, siniflar, dogrulama, agirliklar)
    for uyari in dogrulama.uyarilar:
        log(f"UYARI: {uyari}")
    dogrulama.kontrol_et()  # sızıntı vb. varsa eğitim burada durur
    return tablo, agirliklar, dogrulama


def dosya_sha256(yol: Path) -> str | None:
    if not yol.exists():
        return None
    ozet = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def veri_bilgisi(cfg: Yapilandirma, tablo, veri_sonucu) -> dict:
    """Modelin hangi veriyle eğitildiğini izlemek için registry'ye yazılır (evaluate bu bölmeyi kullanır)."""
    sayilar = {str(k): int(v) for k, v in tablo[cfg.split_column].value_counts().items()}
    return {
        "split_csv": registry.goreli_yol(cfg.mutlak(cfg.split_csv)),
        "split_csv_sha256": dosya_sha256(cfg.mutlak(cfg.split_csv)),
        "bolum_sayilari": sayilar,
        "yakin_komsu_kontrolu": veri_sonucu.yakin_ozet or None,
    }


def egit(cfg: Yapilandirma, surum_etiketi: str | None = None, stage1_yeniden_egit: bool | None = None,
         cihaz_tercihi: str = "auto", log=print) -> dict:
    zaman = datetime.now()
    surum = surum_olustur(zaman, surum_etiketi)
    yeniden = cfg.retrain_stage1 if stage1_yeniden_egit is None else stage1_yeniden_egit
    tohum_ayarla(cfg)
    cihaz = cihaz_sec(cihaz_tercihi)
    log(f"=== {cfg.display_name} ({cfg.plant_id}) | sürüm {surum} | cihaz: {cihaz} ===")
    if cihaz.type == "cuda":
        log(f"Ekran kartı: {torch.cuda.get_device_name(0)}")

    siniflar = sinif_bilgisi_yukle(cfg)
    deneysel_sinif_indeksleri(siniflar.sinif_adlari, cfg.low_reliability_classes)  # tanımsız kimlik varsa erken hata
    if cfg.role == "router":
        from src import router
        router.veri_hazir_mi_kontrol_et(cfg)

    rapor = reporting.rapor_klasoru(cfg, surum)
    tablo, agirliklar, veri_sonucu = veri_hazirla_ve_dogrula(cfg, siniflar, rapor, log=log)
    log(f"Veri: {len(tablo)} görüntü, {siniflar.sayi} sınıf. Raporlar: {rapor}")
    if cfg.augmentation["color_jitter"]:
        log("UYARI: Renk artırma (ColorJitter) YAML'da açıkça etkinleştirilmiş.")

    # Test bölümü eğitimde hazırlanmaz ve kullanılmaz.
    tablo = goruntuleri_hazirla(tablo, cfg, bolumler=(cfg.train_split_name, cfg.validation_split_name), log=log)
    egitim_tablosu = bolum_tablosu(tablo, cfg, cfg.train_split_name)
    dogrulama_tablosu = bolum_tablosu(tablo, cfg, cfg.validation_split_name)
    egitim_loader = dataloader_olustur(egitim_tablosu, cfg, siniflar.sayi, egitim_donusumu(cfg), True)
    dogrulama_loader = dataloader_olustur(dogrulama_tablosu, cfg, siniflar.sayi, degerlendirme_donusumu(cfg), False)
    log(f"Eğitim: {len(egitim_tablosu)} | Doğrulama: {len(dogrulama_tablosu)} (test kullanılmıyor)")

    kayip_fonksiyonu = _kayip_fonksiyonu(cfg, agirliklar, cihaz)
    yollar = model_yollari(cfg, surum)
    gecmis: list = []

    def kaydedici(asama_no: int, yol: Path):
        def _kaydet(model, epoch, kayip, dogruluk):
            checkpoint_kaydet(yol, model, epoch, kayip, dogruluk, siniflar, cfg, asama_no, surum)
        return _kaydet

    # ---- Aşama 1 ----
    mevcut_asama1 = cfg.mutlak(cfg.stage1_checkpoint) if cfg.stage1_checkpoint else None
    if mevcut_asama1 is not None and mevcut_asama1.exists() and not yeniden:
        asama1_yolu = mevcut_asama1
        log(f"Kayıtlı birinci aşama modeli bulundu; yeniden eğitilmeyecek: {asama1_yolu}")
        asama1_kaynagi = "mevcut_checkpoint"
    else:
        if cfg.stage1_epochs < 1:
            raise YapilandirmaHatasi(
                "Yeniden kullanılabilir 'stage1_checkpoint' bulunamadı ve stage1_epochs=0. "
                "stage1_epochs >= 1 yapın veya geçerli bir stage1_checkpoint verin.")
        model = cfg_ile_model_olustur(cfg, siniflar.sayi, cfg.pretrained)
        asama1_hazirla(model)
        model = model.to(cihaz)
        optimizer = optimizer_asama1(model, cfg)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.scheduler_factor, patience=cfg.stage1_scheduler_patience)
        en_iyi1 = _asama_calistir(
            "Aşama 1", 1, model, optimizer, scheduler, egitim_loader, dogrulama_loader, kayip_fonksiyonu,
            cfg.stage1_epochs, cfg.stage1_early_stopping_patience, cihaz, siniflar.sayi, cfg,
            kaydedici(1, yollar["asama1"]), gecmis, log)
        if en_iyi1 is None:
            raise EgitimHatasi("Birinci aşamada hiç model kaydedilemedi.")
        asama1_yolu = yollar["asama1"]
        asama1_kaynagi = "bu_egitimde_uretildi"

    # ---- Aşama 2: temiz model + aşama-1 ağırlıkları ----
    model = cfg_ile_model_olustur(cfg, siniflar.sayi, False)
    asama1_ck = checkpoint_yukle(asama1_yolu, model, siniflar.sayi)
    log(f"Birinci aşama yüklendi (epoch {asama1_ck.get('epoch', '?')}).")
    asama2_hazirla(model, bn_dondur=cfg.freeze_batchnorm)
    model = model.to(cihaz)
    optimizer = optimizer_asama2(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
    en_iyi2 = _asama_calistir(
        "İnce ayar", 2, model, optimizer, scheduler, egitim_loader, dogrulama_loader, kayip_fonksiyonu,
        cfg.fine_tune_epochs, cfg.early_stopping_patience, cihaz, siniflar.sayi, cfg,
        kaydedici(2, yollar["ince_ayar"]), gecmis, log)
    if en_iyi2 is None:
        raise EgitimHatasi("İnce ayarda hiç model kaydedilemedi.")

    # ---- En iyi modelle doğrulama ve güven eşiği (yalnızca doğrulama kümesi) ----
    model = cfg_ile_model_olustur(cfg, siniflar.sayi, False)
    en_iyi_ck = checkpoint_yukle(yollar["ince_ayar"], model, siniflar.sayi)
    model = model.to(cihaz)
    dogrulama = evaluation.modeli_degerlendir(model, dogrulama_loader, kayip_fonksiyonu, cihaz,
                                              siniflar.sayi, cfg.mixed_precision)
    gecici_df = evaluation.tahmin_tablosu_olustur(
        dogrulama_tablosu, dogrulama.olasiliklar, dogrulama.gercekler, siniflar, cfg.confidence_threshold)
    esikler = evaluation.esik_tablosu(gecici_df)
    esik, esik_nedeni = evaluation.esik_sec(esikler, cfg)
    esik_notu = evaluation.esik_guvenilirlik_notu(len(dogrulama_tablosu))
    if esik_notu:
        log(f"UYARI: {esik_notu}")
    checkpoint_guncelle(yollar["ince_ayar"], guven_esigi=float(esik), esik_secimi=esik_nedeni)

    reporting.egitim_gecmisi_yaz(rapor, gecmis)
    reporting.esik_tablosu_yaz(rapor, esikler, esik, esik_nedeni)
    log(f"En iyi epoch: {en_iyi_ck['epoch']} | Doğrulama doğruluğu: %{100 * dogrulama.dogruluk:.2f} | "
        f"Güven eşiği: {esik:.2f} ({esik_nedeni})")

    kayit = registry.kayit_ekle({
        "plant_id": cfg.plant_id,
        "model_version": surum,
        "model_path": registry.goreli_yol(yollar["ince_ayar"]),
        "architecture": cfg.model_architecture,
        "class_count": siniflar.sayi,
        "class_names": list(siniflar.sinif_adlari),
        "turkish_class_names": list(siniflar.turkce_adlar),
        "image_size": cfg.image_size,
        "confidence_threshold": float(esik),
        "validation_accuracy": float(dogrulama.dogruluk),
        "test_accuracy": None,
        "weighted_f1": None,
        "group_based_test_accuracy": None,
        "created_at": zaman.isoformat(timespec="seconds"),
        "config_path": cfg.goreli_yol(),
        "status": "aday",
        "config_hash": cfg.ozet_kodu(),
        "confidence_threshold_source": esik_nedeni,
        "confidence_threshold_note": esik_notu,
        "low_reliability_classes": list(cfg.low_reliability_classes or []),
        "class_categories": siniflar.kategoriler,
        "validation_samples": int(len(dogrulama_tablosu)),
        "data_info": veri_bilgisi(cfg, tablo, veri_sonucu),
        "stage1_source": asama1_kaynagi,
        "stage1_model_path": registry.goreli_yol(asama1_yolu),
        "report_directory": registry.goreli_yol(rapor),
        "notes": "Test sonuçları henüz yok: python src/evaluate.py --plant "
                 f"{cfg.plant_id} --version {surum}",
    }, cfg.registry_yolu())
    log(f"Registry'ye eklendi: durum={kayit['status']}. Test için evaluate komutunu çalıştırın.")
    return {"plant_id": cfg.plant_id, "model_version": surum, "model_path": yollar["ince_ayar"],
            "validation_accuracy": dogrulama.dogruluk, "confidence_threshold": esik,
            "status": kayit["status"], "report_directory": rapor}
