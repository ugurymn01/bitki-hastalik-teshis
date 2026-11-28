
import json
from pathlib import Path
import pandas as pd

# Ana proje klasörü
KOK = Path(__file__).resolve().parent.parent

# Dosya yolları
VERI_KLASORU = KOK / "veri" / "islenmis"
BILGI_TABANI = KOK / "bilgi_tabani" / "bilgi_tabani.csv"

# Deneysel veri setleri
HARIC_TUTULANLAR = {
    "cay_rastgele",
    "mango_gun_deneyi"
}

# Mevcut bilgi tabanını oku
bilgi_tabani = pd.read_csv(
    BILGI_TABANI,
    encoding="utf-8-sig"
).fillna("")

mevcut_kayitlar = set(
    zip(
        bilgi_tabani["bitki_id"],
        bilgi_tabani["sinif_adi"]
    )
)

tum_siniflar = []

# Bütün sınıf bilgisi dosyalarını bul
for dosya in sorted(
    VERI_KLASORU.rglob("*sinif*json")
):

    bitki_id = dosya.parent.name

    if bitki_id in HARIC_TUTULANLAR:
        continue

    with open(dosya, encoding="utf-8-sig") as f:
        veri = json.load(f)

    siniflar = veri.get("sinif_listesi", [])
    turkce_adlar = veri.get(
        "turkce_sinif_adlari", {}
    )

    if not siniflar:
        print(f"UYARI: Sinif listesi bulunamadi: {dosya}")
        continue

    for sinif in siniflar:

        kayit_var = (
            bitki_id, sinif
        ) in mevcut_kayitlar

        tum_siniflar.append({
            "bitki_id": bitki_id,
            "sinif_kodu": sinif,
            "turkce_adi": turkce_adlar.get(
                sinif, sinif
            ),
            "durum": "Mevcut" if kayit_var else "Eksik"
        })

# Sonuç tablosu
df = pd.DataFrame(tum_siniflar)

eksikler = df[df["durum"] == "Eksik"]

print("\n" + "=" * 60)
print("BILGI TABANI KONTROL RAPORU")
print("=" * 60)

print(df.to_string(index=False))

print("\n--- OZET ---")
print("Model grubu sayisi:", df["bitki_id"].nunique())
print("Toplam sinif sayisi:", len(df))
print("Mevcut kayit:", len(df) - len(eksikler))
print("Eksik kayit:", len(eksikler))

if len(df) > 0:
    oran = (len(df) - len(eksikler)) / len(df) * 100
    print(f"Tamamlanma orani: %{oran:.2f}")

# Raporları CSV olarak kaydet
df.to_csv(
    KOK / "bilgi_tabani" / "sinif_listesi.csv",
    index=False,
    encoding="utf-8-sig"
)

eksikler.to_csv(
    KOK / "bilgi_tabani" / "eksik_kayitlar.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRapor dosyalari olusturuldu.")
