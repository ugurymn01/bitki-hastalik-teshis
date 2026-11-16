import pytest
import torch

from src.evaluation import etiketleri_kontrol_et
from src.hatalar import EgitimHatasi, VeriGuvenligiHatasi, cuda_korumasi
from src.models import (asama1_hazirla, asama2_hazirla, checkpoint_yukle, cikti_boyutunu_kontrol_et,
                        model_olustur, model_yollari, surum_olustur)


def test_model_cikti_boyutu_sinif_sayisiyla_uyumlu():
    model = model_olustur("resnet18", 5, onceden_egitimli=False).eval()
    with torch.inference_mode():
        cikti = model(torch.zeros(2, 3, 64, 64))
    assert tuple(cikti.shape) == (2, 5)
    cikti_boyutunu_kontrol_et(cikti, 5, 2)


def test_yanlis_cikti_boyutu_anlasilir_hata_verir():
    with pytest.raises(EgitimHatasi, match="çıktı şekli"):
        cikti_boyutunu_kontrol_et(torch.zeros(2, 4), 5)
    with pytest.raises(EgitimHatasi, match="örnek sayısı"):
        cikti_boyutunu_kontrol_et(torch.zeros(3, 5), 5, 2)


def test_batch_etiket_araligi_cuda_oncesi_kontrol_edilir():
    etiketleri_kontrol_et(torch.tensor([0, 1, 2]), 3)
    with pytest.raises(VeriGuvenligiHatasi, match="0-2"):
        etiketleri_kontrol_et(torch.tensor([0, 3]), 3)
    with pytest.raises(VeriGuvenligiHatasi):
        etiketleri_kontrol_et(torch.tensor([-1, 0]), 3)


def test_asama_dondurma_kurallari():
    model = model_olustur("resnet18", 3)
    asama1_hazirla(model)
    egitilen = {n for n, p in model.named_parameters() if p.requires_grad}
    assert egitilen == {"fc.1.weight", "fc.1.bias"}
    asama2_hazirla(model)
    egitilen = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert egitilen == {"layer4", "fc"}
    asama2_hazirla(model, bn_dondur=True)
    assert not any(p.requires_grad for n, p in model.named_parameters() if "layer4" in n and "bn" in n)


def test_cuda_hatalari_anlasilir_mesaja_cevrilir():
    with pytest.raises(EgitimHatasi, match="batch_size"):
        with cuda_korumasi("Eğitim"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    with pytest.raises(EgitimHatasi, match="etiket"):
        with cuda_korumasi("Eğitim"):
            raise RuntimeError("CUDA error: device-side assert triggered")
    with pytest.raises(RuntimeError, match="başka"):
        with cuda_korumasi("Eğitim"):
            raise RuntimeError("başka bir hata")


def test_yanlis_sinif_sayili_checkpoint_reddedilir(tmp_path):
    kaynak = model_olustur("resnet18", 3)
    yol = tmp_path / "m.pt"
    torch.save({"model_state_dict": kaynak.state_dict(), "sinif_sayisi": 3}, yol)
    with pytest.raises(EgitimHatasi, match="3 sınıflı"):
        checkpoint_yukle(yol, model_olustur("resnet18", 5), 5)


def test_model_yollari_mevcut_dosyanin_uzerine_yazmaz(cfg):
    surum = surum_olustur(etiket="t")
    yollar = model_yollari(cfg, surum)
    yollar["ince_ayar"].write_bytes(b"x")
    with pytest.raises(EgitimHatasi, match="üzerine yazılmaz"):
        model_yollari(cfg, surum)
    assert yollar["ince_ayar"].read_bytes() == b"x"
