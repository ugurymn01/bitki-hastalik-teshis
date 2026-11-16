"""Demoda hangi model sürümünün kullanılacağı. demo.py ve demo_modelleri.py aynı kuralı kullanır."""

HARIC = {"cay_rastgele", "mango_gun_deneyi"}  # deney modelleri demoda gösterilmez


def sec(model_kayitlari):
    """Her bitki için tek kayıt seçer: aktif varsa o, yoksa en yeni aday. Arşiv, deney ve augmentation sürümleri hariç."""
    secim = {}
    for m in model_kayitlari:
        if m["plant_id"] in HARIC or m["status"] not in ("aktif", "aday") or m["model_version"].endswith("augmentation"):
            continue
        anahtar = (m["status"] == "aktif", m["created_at"])
        onceki = secim.get(m["plant_id"])
        if onceki is None or anahtar > (onceki["status"] == "aktif", onceki["created_at"]):
            secim[m["plant_id"]] = m
    return secim
