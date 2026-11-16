"""Model oluşturma, aşama bazlı dondurma ve checkpoint işlemleri."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models as tv_models

from src.config import SinifBilgisi, Yapilandirma
from src.hatalar import EgitimHatasi

_AGIRLIKLAR = {
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "resnet34": ("resnet34", "ResNet34_Weights"),
    "resnet50": ("resnet50", "ResNet50_Weights"),
}


def model_olustur(mimari: str, sinif_sayisi: int, onceden_egitimli: bool = False,
                  dropout: float = 0.30) -> nn.Module:
    """ResNet + Dropout/Linear sınıflandırıcı. ImageNet ağırlıkları isteğe bağlıdır."""
    if mimari not in _AGIRLIKLAR:
        raise EgitimHatasi(f"Desteklenmeyen mimari: {mimari}")
    fonksiyon_adi, agirlik_adi = _AGIRLIKLAR[mimari]
    agirliklar = getattr(tv_models, agirlik_adi).DEFAULT if onceden_egitimli else None
    try:
        model = getattr(tv_models, fonksiyon_adi)(weights=agirliklar)
    except Exception as hata:  # ağ/önbellek sorunları (URLError, HTTPError vb.)
        if onceden_egitimli:
            raise EgitimHatasi(
                "ImageNet ön eğitimli ağırlıklar indirilemedi/yüklenemedi. İnternet bağlantısını "
                "kontrol edin veya YAML'da 'pretrained: false' ile birlikte mevcut bir "
                f"'stage1_checkpoint' kullanın. Ayrıntı: {hata}") from hata
        raise
    giris = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(giris, sinif_sayisi))
    return model


def cfg_ile_model_olustur(cfg: Yapilandirma, sinif_sayisi: int, onceden_egitimli: bool) -> nn.Module:
    return model_olustur(cfg.model_architecture, sinif_sayisi, onceden_egitimli, cfg.dropout)


def batchnorm_dondur(model: nn.Module) -> None:
    """BatchNorm parametrelerini dondurur (istatistikler eğitim döngüsünde eval modunda tutulur)."""
    for katman in model.modules():
        if isinstance(katman, nn.BatchNorm2d):
            for parametre in katman.parameters():
                parametre.requires_grad = False


def asama1_hazirla(model: nn.Module) -> None:
    """Birinci aşama: backbone donuk, yalnızca sınıflandırıcı (fc) eğitilir."""
    for parametre in model.parameters():
        parametre.requires_grad = False
    for parametre in model.fc.parameters():
        parametre.requires_grad = True


def asama2_hazirla(model: nn.Module, bn_dondur: bool = False) -> None:
    """İkinci aşama: layer4 + sınıflandırıcı birlikte ince ayarlanır."""
    for parametre in model.parameters():
        parametre.requires_grad = False
    for parametre in model.layer4.parameters():
        parametre.requires_grad = True
    for parametre in model.fc.parameters():
        parametre.requires_grad = True
    if bn_dondur:
        batchnorm_dondur(model)


def optimizer_asama1(model: nn.Module, cfg: Yapilandirma):
    return torch.optim.AdamW(model.fc.parameters(), lr=cfg.stage1_learning_rate,
                             weight_decay=cfg.weight_decay)


def optimizer_asama2(model: nn.Module, cfg: Yapilandirma):
    layer4 = [p for p in model.layer4.parameters() if p.requires_grad]
    sinifl = [p for p in model.fc.parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": layer4, "lr": cfg.backbone_learning_rate},
        {"params": sinifl, "lr": cfg.classifier_learning_rate},
    ], weight_decay=cfg.weight_decay)


def cikti_boyutunu_kontrol_et(ciktilar: torch.Tensor, sinif_sayisi: int,
                              batch_boyutu: int | None = None) -> None:
    """Model çıktısı (batch, sinif_sayisi) şeklinde olmalı."""
    if ciktilar.ndim != 2 or ciktilar.shape[1] != sinif_sayisi:
        raise EgitimHatasi(
            f"Model çıktı şekli hatalı: {tuple(ciktilar.shape)}; beklenen: "
            f"(batch, {sinif_sayisi}). Sınıf sayısı ile model/checkpoint uyuşmuyor olabilir.")
    if batch_boyutu is not None and ciktilar.shape[0] != batch_boyutu:
        raise EgitimHatasi(
            f"Model çıktısındaki örnek sayısı {ciktilar.shape[0]}; girdi batch boyutu {batch_boyutu}.")


def surum_olustur(zaman: datetime | None = None, etiket: str | None = None) -> str:
    zaman = zaman or datetime.now()
    surum = "v" + zaman.strftime("%Y%m%d-%H%M%S")
    if etiket:
        guvenli = "".join(c if c.isalnum() or c in "-_" else "-" for c in etiket)
        surum += f"-{guvenli}"
    return surum


def model_yollari(cfg: Yapilandirma, surum: str) -> dict:
    """Sürümlü yeni model yolları. Var olan hiçbir dosyanın üzerine yazılmaz."""
    klasor = cfg.model_klasoru()
    klasor.mkdir(parents=True, exist_ok=True)
    onek = f"{cfg.model_architecture}_{cfg.plant_id}_{surum}"
    yollar = {"asama1": klasor / f"{onek}_asama1.pt", "ince_ayar": klasor / f"{onek}_ince_ayar.pt"}
    for yol in yollar.values():
        if yol.exists():
            raise EgitimHatasi(f"Model dosyası zaten var, üzerine yazılmaz: {yol}. "
                               "Farklı bir sürüm etiketi kullanın.")
    return yollar


def checkpoint_kaydet(yol: Path, model: nn.Module, epoch: int, dogrulama_kaybi: float,
                      dogrulama_dogrulugu: float, siniflar: SinifBilgisi, cfg: Yapilandirma,
                      asama: int, surum: str, ek: dict | None = None) -> None:
    veri = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "dogrulama_kaybi": float(dogrulama_kaybi),
        "dogrulama_dogrulugu": float(dogrulama_dogrulugu),
        "sinif_adlari": list(siniflar.sinif_adlari),
        "turkce_sinif_adlari": list(siniflar.turkce_adlar),
        "sinif_sayisi": int(siniflar.sayi),
        "goruntu_boyutu": int(cfg.image_size),
        "yapilandirma": cfg.sozluk(),
        "asama": int(asama),
        "model_mimarisi": cfg.model_architecture,
        "model_surumu": surum,
        "plant_id": cfg.plant_id,
    }
    if ek:
        veri.update(ek)
    torch.save(veri, yol)


def checkpoint_oku(yol: Path) -> dict:
    yol = Path(yol)
    if not yol.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {yol}")
    return torch.load(yol, map_location="cpu", weights_only=True)


def checkpoint_guncelle(yol: Path, **ek) -> None:
    """Bu eğitimde üretilmiş checkpoint'e ek alan yazar (örn. seçilen güven eşiği)."""
    veri = checkpoint_oku(yol)
    veri.update(ek)
    torch.save(veri, yol)


def checkpoint_yukle(yol: Path, model: nn.Module, beklenen_sinif_sayisi: int) -> dict:
    checkpoint = checkpoint_oku(yol)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise EgitimHatasi(f"{yol} içinde 'model_state_dict' yok; geçerli bir checkpoint değil.")
    kayitli = checkpoint.get("sinif_sayisi")
    fc_anahtari = "fc.1.weight"
    if kayitli is None and fc_anahtari in state:
        kayitli = int(state[fc_anahtari].shape[0])
    if kayitli is not None and int(kayitli) != beklenen_sinif_sayisi:
        raise EgitimHatasi(
            f"Checkpoint {kayitli} sınıflı, beklenen {beklenen_sinif_sayisi}: {yol}")
    try:
        model.load_state_dict(state)
    except RuntimeError as hata:
        raise EgitimHatasi(
            f"Checkpoint bu model mimarisiyle uyumsuz ({yol}). Mimari ve sınıf sayısını "
            f"kontrol edin. Ayrıntı: {hata}") from hata
    return checkpoint
