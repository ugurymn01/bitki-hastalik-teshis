"""Veri tablosu okuma, güvenlik kontrolleri, Dataset ve DataLoader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import benzerlik
from src.config import PROJE_KOKU, SinifBilgisi, Yapilandirma
from src.hatalar import VeriGuvenligiHatasi

ETIKET_SUTUNU = "_etiket"


def tabloyu_oku(yol: Path) -> pd.DataFrame:
    return pd.read_csv(yol, encoding="utf-8-sig")


def yolu_coz(deger) -> str:
    """CSV'deki görüntü yolunu bu makinedeki gerçek yola çevirir.

    - Göreli yollar proje köküne göre çözülür (yeni CSV'ler göreli yazılır).
    - Mutlak yol varsa aynen kullanılır.
    - Mutlak yol yoksa (proje başka klasöre/makineye taşınmış) yolun proje içindeki kısmı
      (proje klasörü adından veya 'veri' klasöründen sonrası) proje köküne bağlanarak denenir.
    """
    metin = str(deger).strip()
    if not metin or metin.lower() == "nan":
        return metin
    yol = Path(metin)
    if not yol.is_absolute():
        return str(PROJE_KOKU / yol)
    if yol.exists():
        return str(yol)
    parcalar = yol.parts
    for ayirac in (PROJE_KOKU.name, "veri"):
        if ayirac in parcalar:
            sira = parcalar.index(ayirac)
            aday = PROJE_KOKU.joinpath(*(parcalar[sira + 1:] if ayirac == PROJE_KOKU.name else parcalar[sira:]))
            if aday.exists():
                return str(aday)
    return metin


def yollari_coz(tablo: pd.DataFrame, sutun: str) -> pd.DataFrame:
    tablo = tablo.copy()
    if sutun in tablo.columns:
        tablo[sutun] = tablo[sutun].map(yolu_coz)
    return tablo


def bolum_tablosunu_yukle(cfg: Yapilandirma, dosya_yaz: bool = True, log=print) -> pd.DataFrame:
    """split_csv'yi okur. Yoksa ve split_csv_parts verilmişse parçalardan birleştirir.

    Birleştirilen tablo yalnızca split_csv yolu boşsa yeni dosya olarak yazılır;
    mevcut hiçbir dosyanın üzerine yazılmaz ve veri yeniden bölünmez.
    """
    yol = cfg.mutlak(cfg.split_csv)
    if yol.exists():
        return yollari_coz(tabloyu_oku(yol), cfg.raw_image_column)
    if not cfg.split_csv_parts:
        raise FileNotFoundError(
            f"Veri bölme dosyası bulunamadı: {yol}\n"
            "YAML'daki 'split_csv' yolunu kontrol edin veya 'split_csv_parts' tanımlayın.")
    parcalar = []
    for bolum_adi, parca_yolu in cfg.split_csv_parts.items():
        parca = cfg.mutlak(parca_yolu)
        if not parca.exists():
            raise FileNotFoundError(f"'{bolum_adi}' bölümü için CSV bulunamadı: {parca}")
        tablo = tabloyu_oku(parca)
        tablo[cfg.split_column] = bolum_adi
        parcalar.append(tablo)
    birlesik = pd.concat(parcalar, ignore_index=True)
    if dosya_yaz:
        yol.parent.mkdir(parents=True, exist_ok=True)
        birlesik.to_csv(yol, index=False, encoding="utf-8-sig")
        log(f"Bölüm CSV'leri birleştirildi (mevcut dosyalara dokunulmadı): {yol}")
    return yollari_coz(birlesik, cfg.raw_image_column)


def etiketleri_coz(tablo: pd.DataFrame, cfg: Yapilandirma, siniflar: SinifBilgisi) -> pd.DataFrame:
    """label_column'daki sınıf indekslerini veya sınıf adlarını tamsayı etikete çevirir."""
    if cfg.label_column not in tablo.columns:
        raise VeriGuvenligiHatasi(f"Etiket sütunu tabloda yok: '{cfg.label_column}'")
    sutun = tablo[cfg.label_column]
    tablo = tablo.copy()
    if sutun.isna().any():
        raise VeriGuvenligiHatasi(
            f"'{cfg.label_column}' sütununda {int(sutun.isna().sum())} boş etiket var.")
    sayisal = pd.to_numeric(sutun, errors="coerce")
    if not sayisal.isna().any():
        if (sayisal != sayisal.round()).any():
            raise VeriGuvenligiHatasi("Etiketler tam sayı olmalı.")
        tablo[ETIKET_SUTUNU] = sayisal.astype(int)
    else:
        sozluk = {ad: i for i, ad in enumerate(siniflar.sinif_adlari)}
        sozluk.update({ad: i for i, ad in enumerate(siniflar.turkce_adlar)})
        esleme = sutun.astype(str).map(sozluk)
        if esleme.isna().any():
            bilinmeyen = sorted(sutun[esleme.isna()].astype(str).unique())[:10]
            raise VeriGuvenligiHatasi(
                f"Tanımsız sınıf adları var: {bilinmeyen}. Beklenen: {siniflar.sinif_adlari}")
        tablo[ETIKET_SUTUNU] = esleme.astype(int)
    etiket_araligini_kontrol_et(tablo[ETIKET_SUTUNU], siniflar.sayi)
    return tablo


def etiket_araligini_kontrol_et(etiketler, sinif_sayisi: int) -> None:
    """Etiketler 0 ile sinif_sayisi-1 arasında olmalı (CUDA device-side assert'i önler)."""
    degerler = pd.Series(etiketler)
    gecersiz = degerler[(degerler < 0) | (degerler >= sinif_sayisi)]
    if len(gecersiz):
        raise VeriGuvenligiHatasi(
            f"Etiket aralığı hatalı: bulunan {sorted(degerler.unique().tolist())}; "
            f"beklenen 0-{sinif_sayisi - 1} (geçersiz etiketli {len(gecersiz)} satır).")


def grup_sizintisi_bul(tablo: pd.DataFrame, grup_sutunu: str, bolum_sutunu: str) -> pd.DataFrame:
    """Birden fazla bölüme dağılmış benzerlik gruplarını döndürür (boşsa sızıntı yok)."""
    ozet = (tablo.groupby(grup_sutunu)[bolum_sutunu]
            .agg(bolum_sayisi="nunique", bulundugu_bolumler=lambda x: ", ".join(sorted(map(str, set(x)))))
            .reset_index())
    ozet = ozet.rename(columns={grup_sutunu: "benzerlik_grubu"})
    return ozet[ozet["bolum_sayisi"] > 1].reset_index(drop=True)


def ortak_deger_sayisi(tablo: pd.DataFrame, sutun: str, bolum_sutunu: str, a: str, b: str) -> int:
    x = set(tablo.loc[tablo[bolum_sutunu] == a, sutun].dropna())
    y = set(tablo.loc[tablo[bolum_sutunu] == b, sutun].dropna())
    return len(x & y)


@dataclass
class DogrulamaSonucu:
    hatalar: list = field(default_factory=list)
    uyarilar: list = field(default_factory=list)
    sizinti_ozeti: pd.DataFrame = field(default_factory=pd.DataFrame)
    sizinti_ayrinti: pd.DataFrame = field(default_factory=pd.DataFrame)
    yakin_ciftler: pd.DataFrame = field(default_factory=pd.DataFrame)  # bağımsız hash kontrolü
    yakin_ozet: dict = field(default_factory=dict)

    def kontrol_et(self) -> None:
        if self.hatalar:
            raise VeriGuvenligiHatasi(
                "Veri güvenliği kontrolü başarısız; eğitim başlatılmadı:\n  - "
                + "\n  - ".join(self.hatalar))


def _goruntu_var_mi(satir, cfg: Yapilandirma) -> bool:
    ham = satir.get(cfg.raw_image_column)
    if isinstance(ham, str) and ham.strip() and Path(ham).exists():
        return True
    hazir = satir.get(cfg.prepared_image_column) if cfg.prepared_image_column in satir.index else None
    return isinstance(hazir, str) and bool(hazir.strip()) and Path(hazir).exists()


def veri_dogrula(tablo: pd.DataFrame, cfg: Yapilandirma, sinif_sayisi: int,
                 dosyalari_kontrol_et: bool = True) -> DogrulamaSonucu:
    """Bölüm, etiket, grup sızıntısı ve dosya kontrolleri. Hataları toplar, sonra tek seferde bildirir."""
    sonuc = DogrulamaSonucu()
    h, u = sonuc.hatalar, sonuc.uyarilar

    gerekli = [cfg.raw_image_column, cfg.label_column, cfg.group_column, cfg.split_column]
    eksik_sutun = [s for s in gerekli if s not in tablo.columns]
    if eksik_sutun:
        h.append(f"Tabloda eksik sütunlar var: {eksik_sutun}")
        return sonuc

    bolumler = [cfg.train_split_name, cfg.validation_split_name, cfg.test_split_name]
    bilinmeyen = sorted(set(tablo[cfg.split_column].astype(str)) - set(bolumler))
    if bilinmeyen:
        h.append(f"Beklenmeyen bölüm adları: {bilinmeyen}; beklenen: {bolumler}")
    for bolum in bolumler:
        if int((tablo[cfg.split_column] == bolum).sum()) == 0:
            h.append(f"'{bolum}' bölümü boş.")

    if ETIKET_SUTUNU in tablo.columns:
        try:
            etiket_araligini_kontrol_et(tablo[ETIKET_SUTUNU], sinif_sayisi)
        except VeriGuvenligiHatasi as hata:
            h.append(str(hata))
        egitim = tablo[tablo[cfg.split_column] == cfg.train_split_name]
        eksik_sinif = sorted(set(range(sinif_sayisi)) - set(egitim[ETIKET_SUTUNU]))
        if eksik_sinif:
            h.append(f"Eğitim bölümünde hiç örneği olmayan sınıf indeksleri: {eksik_sinif}")
        for bolum in (cfg.validation_split_name, cfg.test_split_name):
            alt = tablo[tablo[cfg.split_column] == bolum]
            if len(alt):
                yok = sorted(set(range(sinif_sayisi)) - set(alt[ETIKET_SUTUNU]))
                if yok:
                    u.append(f"'{bolum}' bölümünde örneği olmayan sınıf indeksleri: {yok}")

    # Yol sütunu boşlukları
    bos_yol = tablo[cfg.raw_image_column].isna() | (tablo[cfg.raw_image_column].astype(str).str.strip() == "")
    if bos_yol.any():
        h.append(f"'{cfg.raw_image_column}' sütununda {int(bos_yol.sum())} boş/bozuk yol var.")

    # Grup bilgisi
    bos_grup = tablo[cfg.group_column].isna()
    if bos_grup.any():
        h.append(f"'{cfg.group_column}' sütununda {int(bos_grup.sum())} boş benzerlik grubu var.")

    # Sızıntı: grup ve dosya yolu
    gecerli = tablo[~bos_grup]
    sonuc.sizinti_ayrinti = grup_sizintisi_bul(gecerli, cfg.group_column, cfg.split_column)
    satirlar = []
    ciftler = [(cfg.train_split_name, cfg.validation_split_name),
               (cfg.train_split_name, cfg.test_split_name),
               (cfg.validation_split_name, cfg.test_split_name)]
    for a, b in ciftler:
        for sutun, ad in ((cfg.raw_image_column, "dosya_yolu"), (cfg.group_column, "benzerlik_grubu")):
            satirlar.append({"kontrol": f"{a} - {b} ortak {ad}",
                             "ortak_deger_sayisi": ortak_deger_sayisi(tablo, sutun, cfg.split_column, a, b)})
    sonuc.sizinti_ozeti = pd.DataFrame(satirlar)
    if len(sonuc.sizinti_ayrinti):
        h.append(f"{len(sonuc.sizinti_ayrinti)} benzerlik grubu birden fazla bölüme dağılmış "
                 "(veri sızıntısı). Ayrıntı veri sızıntısı raporunda.")
    ortak_yol = sonuc.sizinti_ozeti[sonuc.sizinti_ozeti["kontrol"].str.contains("dosya_yolu")]
    if int(ortak_yol["ortak_deger_sayisi"].sum()) > 0:
        h.append("Aynı dosya yolu birden fazla bölümde bulunuyor (veri sızıntısı).")

    # Aynı grupta farklı etiket
    if ETIKET_SUTUNU in tablo.columns:
        celiskili = (gecerli.groupby(cfg.group_column)[ETIKET_SUTUNU].nunique() > 1).sum()
        if celiskili:
            u.append(f"{int(celiskili)} benzerlik grubunda birden fazla farklı etiket var.")

    # Eksik dosya
    if dosyalari_kontrol_et and not bos_yol.all():
        eksik = [str(s[cfg.raw_image_column]) for _, s in tablo[~bos_yol].iterrows()
                 if not _goruntu_var_mi(s, cfg)]
        if eksik:
            h.append(f"{len(eksik)} görüntü dosyası bulunamadı. Örnek: {eksik[0]}")

    # Bağımsız yakın-komşu kontrolü: CSV'deki grup bilgisine güvenmez, görüntüleri yeniden hash'ler.
    if dosyalari_kontrol_et and not h and cfg.near_duplicate_policy != "off" and ETIKET_SUTUNU in tablo.columns:
        yakin_komsu_kontrolu(tablo, cfg, sonuc)
    return sonuc


def yakin_komsu_kontrolu(tablo: pd.DataFrame, cfg: Yapilandirma, sonuc: DogrulamaSonucu) -> None:
    """Bölümler arasındaki (dHash/pHash) yakın görüntü çiftlerini bulur ve politikaya göre bildirir."""
    ciftler = benzerlik.bolumler_arasi_yakin_ciftler(
        tablo, cfg.raw_image_column, cfg.split_column, cfg.group_column, ETIKET_SUTUNU,
        cfg.near_duplicate_dhash_threshold, cfg.near_duplicate_phash_threshold,
        cfg.near_duplicate_embedding_threshold or None)
    ayni_sinif = ciftler[ciftler["sinif_a"] == ciftler["sinif_b"]].reset_index(drop=True)
    farkli_sinif = ciftler[ciftler["sinif_a"] != ciftler["sinif_b"]]
    ozet = benzerlik.yakin_cift_ozeti(ayni_sinif, len(tablo), cfg.test_split_name)
    ozet.update({
        "dhash_esigi": cfg.near_duplicate_dhash_threshold, "phash_esigi": cfg.near_duplicate_phash_threshold,
        "embedding_esigi": cfg.near_duplicate_embedding_threshold,
        "farkli_sinifli_yakin_cift": int(len(farkli_sinif)),
        "test_goruntu_sayisi": int((tablo[cfg.split_column] == cfg.test_split_name).sum()),
        "politika": cfg.near_duplicate_policy,
    })
    sonuc.yakin_ciftler, sonuc.yakin_ozet = ciftler, ozet
    if ozet["yakin_cift_sayisi"]:
        mesaj = (f"Bölümler arasında {ozet['yakin_cift_sayisi']} yakın komşu çifti bulundu "
                 f"(dHash<={cfg.near_duplicate_dhash_threshold} ve pHash<={cfg.near_duplicate_phash_threshold}"
                 + (f", veya gömme kosinüsü>={cfg.near_duplicate_embedding_threshold}" if cfg.near_duplicate_embedding_threshold else "")
                 + "); "
                 f"{ozet['etkilenen_goruntu_sayisi']} görüntü etkileniyor, test görüntülerinin "
                 f"{ozet.get('test_goruntusu_etkilenen', 0)}/{ozet['test_goruntu_sayisi']}'i. "
                 "Aynı nesnenin tekrar çekimleri sızıntı yaratıp test doğruluğunu şişirebilir; "
                 "çiftler yakın komşu raporunda.")
        (sonuc.hatalar if cfg.near_duplicate_policy == "error" else sonuc.uyarilar).append(mesaj)
    if len(farkli_sinif):
        sonuc.uyarilar.append(f"{len(farkli_sinif)} yakın görüntü çiftinin etiketleri farklı (olası etiket çelişkisi).")


class GoruntuVeriSeti(Dataset):
    """Hazır (224x224) görüntüleri okur; her örnekte etiket aralığını doğrular."""

    def __init__(self, tablo: pd.DataFrame, donusum, sinif_sayisi: int, goruntu_sutunu: str,
                 etiket_sutunu: str = ETIKET_SUTUNU):
        self.tablo = tablo.reset_index(drop=True).copy()
        self.donusum = donusum
        self.sinif_sayisi = sinif_sayisi
        self.goruntu_sutunu = goruntu_sutunu
        self.etiket_sutunu = etiket_sutunu

    def __len__(self) -> int:
        return len(self.tablo)

    def __getitem__(self, indeks: int):
        satir = self.tablo.iloc[indeks]
        etiket = int(satir[self.etiket_sutunu])
        if not 0 <= etiket < self.sinif_sayisi:
            raise ValueError(f"Geçersiz etiket: {etiket}; satır: {indeks}; "
                             f"beklenen aralık 0-{self.sinif_sayisi - 1}")
        with Image.open(satir[self.goruntu_sutunu]) as goruntu:
            goruntu = goruntu.convert("RGB")
            goruntu = self.donusum(goruntu)
        return goruntu, etiket


def bolum_tablosu(tablo: pd.DataFrame, cfg: Yapilandirma, bolum: str) -> pd.DataFrame:
    return tablo[tablo[cfg.split_column] == bolum].reset_index(drop=True)


def dataloader_olustur(tablo: pd.DataFrame, cfg: Yapilandirma, sinif_sayisi: int, donusum,
                       karistir: bool) -> DataLoader:
    veri_seti = GoruntuVeriSeti(tablo, donusum, sinif_sayisi, cfg.prepared_image_column)
    uretec = torch.Generator()
    uretec.manual_seed(cfg.random_seed)
    return DataLoader(
        veri_seti, batch_size=cfg.batch_size, shuffle=karistir, num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(), generator=uretec if karistir else None,
        persistent_workers=cfg.num_workers > 0,
    )
