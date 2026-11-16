"""Nihai test ve dış doğrulama değerlendirmesi.

Kullanım:
    python src/evaluate.py --plant kahve [--version v...] [--yeniden-degerlendir]
    python src/evaluate.py --plant narenciye --dis-dogrulama      (yalnızca raporlama; model seçiminde KULLANILMAZ)

Test kümesi yalnızca bu komutla kullanılır. Değerlendirme, modelin EĞİTİLDİĞİ bölme dosyasıyla
yapılır (registry `data_info.split_csv`); dosya sonradan değiştiyse (SHA256 farklıysa) durur.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import benzerlik, evaluation, registry, reporting
from src.config import SinifBilgisi, Yapilandirma, deneysel_sinif_indeksleri, sinif_bilgisi_yukle, yukle
from src.datasets import (ETIKET_SUTUNU, bolum_tablosu, bolum_tablosunu_yukle, dataloader_olustur,
                          etiketleri_coz, tabloyu_oku, veri_dogrula, yollari_coz)
from src.hatalar import KayitDefteriHatasi, ProjeHatasi, VeriGuvenligiHatasi, konsolu_utf8_yap
from src.models import checkpoint_oku, checkpoint_yukle, model_olustur
from src.predict import _model_ayari
from src.preprocessing import degerlendirme_donusumu, goruntuleri_hazirla
from src.training import cihaz_sec, dosya_sha256


def _model_ve_veri_ayari(kayit: dict) -> tuple[dict, Yapilandirma, Yapilandirma, SinifBilgisi, Path]:
    """Checkpoint, modelin kendi ayarı (ön işleme/mimari) ve eğitildiği veri ayarı (bölme dosyası)."""
    model_yolu = registry.mutlak_yol(kayit["model_path"])
    checkpoint = checkpoint_oku(model_yolu)
    model_cfg = _model_ayari(kayit, checkpoint)
    veri_cfg = yukle(registry.mutlak_yol(kayit["config_path"]))
    bilgi = kayit.get("data_info") or {}
    if bilgi.get("split_csv"):
        # Model hangi bölmeyle eğitildiyse onunla değerlendirilir (YAML sonradan değişmiş olabilir).
        veri_cfg = replace(veri_cfg, split_csv=bilgi["split_csv"], split_csv_parts=None)
        beklenen = bilgi.get("split_csv_sha256")
        gercek = dosya_sha256(veri_cfg.mutlak(veri_cfg.split_csv))
        if beklenen and gercek != beklenen:
            raise KayitDefteriHatasi(
                f"{bilgi['split_csv']} modelin eğitiminden sonra değişmiş (SHA256 uyuşmuyor). "
                "Test bölümü değişmiş olabileceği için değerlendirme durduruldu.")
    siniflar = SinifBilgisi(list(kayit["class_names"]), list(kayit["turkish_class_names"]),
                            kayit.get("class_categories"))
    guncel = sinif_bilgisi_yukle(veri_cfg)
    if guncel.sinif_adlari != siniflar.sinif_adlari:
        raise KayitDefteriHatasi("Registry sınıf listesi ile YAML sınıf bilgisi uyuşmuyor; "
                                 "model yanlış sınıflarla değerlendirilmesin diye durduruldu.")
    return checkpoint, model_cfg, veri_cfg, siniflar, registry.mutlak_yol(kayit["model_path"])


def _cikarim(kayit, model_cfg, veri_cfg, siniflar, model_yolu, tablo, cihaz_tercihi):
    loader = dataloader_olustur(tablo, veri_cfg, siniflar.sayi, degerlendirme_donusumu(model_cfg), False)
    cihaz = cihaz_sec(cihaz_tercihi)
    model = model_olustur(kayit["architecture"], siniflar.sayi, False, model_cfg.dropout)
    checkpoint_yukle(model_yolu, model, siniflar.sayi)
    model = model.to(cihaz)
    return evaluation.modeli_degerlendir(model, loader, None, cihaz, siniflar.sayi, model_cfg.mixed_precision)


def degerlendir(plant_id: str, surum: str | None = None, yeniden: bool = False, registry_yolu=None,
                cihaz_tercihi: str = "auto", log=print) -> dict:
    kayit = registry.kayit_bul(plant_id, surum, registry_yolu)
    surum = kayit["model_version"]
    if kayit["test_accuracy"] is not None and not yeniden:
        raise KayitDefteriHatasi(
            f"{plant_id}/{surum} için test sonucu zaten kayıtlı (%{kayit['test_accuracy'] * 100:.2f}). "
            "Test kümesine tekrar bakmamak için değerlendirme atlandı; gerçekten gerekiyorsa "
            "--yeniden-degerlendir kullanın.")

    _, model_cfg, veri_cfg, siniflar, model_yolu = _model_ve_veri_ayari(kayit)
    tablo = etiketleri_coz(bolum_tablosunu_yukle(veri_cfg, log=log), veri_cfg, siniflar)
    veri_dogrula(tablo, veri_cfg, siniflar.sayi, dosyalari_kontrol_et=False).kontrol_et()
    hazirlama_cfg = replace(veri_cfg, preprocessing=model_cfg.preprocessing, image_size=model_cfg.image_size)
    tablo = goruntuleri_hazirla(tablo, hazirlama_cfg, bolumler=(veri_cfg.test_split_name,), log=log)
    test_tablosu = bolum_tablosu(tablo, veri_cfg, veri_cfg.test_split_name)
    cikarim = _cikarim(kayit, model_cfg, veri_cfg, siniflar, model_yolu, test_tablosu, cihaz_tercihi)

    esik = float(kayit["confidence_threshold"])  # doğrulama/eğitim sırasında belirlenmiş eşik
    deneysel = deneysel_sinif_indeksleri(siniflar.sinif_adlari, kayit.get("low_reliability_classes"))
    tahmin_df = evaluation.tahmin_tablosu_olustur(test_tablosu, cikarim.olasiliklar, cikarim.gercekler,
                                                  siniflar, esik, deneysel)
    ozet = evaluation.ozet_metrikleri(tahmin_df, siniflar, esik)
    grup_dogrulugu, grup_sayisi = evaluation.grup_bazli_dogruluk(tahmin_df, siniflar, veri_cfg.group_column)
    sinif_bazli = evaluation.sinif_bazli_sonuclar(tahmin_df, siniflar)
    kategori_tablosu = evaluation.kategori_bazli_sonuclar(tahmin_df, siniflar) if siniflar.kategoriler else None
    if kategori_tablosu is not None:
        ozet["kategori_bazli"] = kategori_tablosu.to_dict(orient="records")
    ozet.update({
        "model": kayit["architecture"], "plant_id": plant_id, "model_surumu": surum,
        "grup_bazli_test_dogrulugu": grup_dogrulugu, "test_grup_sayisi": grup_sayisi,
        "zayif_destekli_siniflar": sinif_bazli.loc[sinif_bazli["uyari"] != "", "turkce_sinif"].tolist(),
        "degerlendirme_zamani": datetime.now().isoformat(timespec="seconds"),
    })

    klasor = reporting.rapor_klasoru(veri_cfg, surum)
    reporting.test_sonuclari_yaz(klasor, tahmin_df)
    reporting.performans_ozeti_yaz(klasor, ozet)
    reporting.sinif_bazli_yaz(klasor, sinif_bazli)
    if kategori_tablosu is not None:
        reporting.kategori_bazli_yaz(klasor, kategori_tablosu)
    matris = evaluation.karisiklik_matrisi(tahmin_df, siniflar)
    reporting.karisiklik_matrisi_yaz(klasor, matris, f"{veri_cfg.display_name} — test karışıklık matrisi")
    reporting.yuksek_guvenli_yanlislar_yaz(klasor, evaluation.yuksek_guvenli_yanlislar(tahmin_df, esik))
    reporting.siniflandirma_raporu_yaz(klasor, evaluation.siniflandirma_raporu(tahmin_df, siniflar))

    farklar = registry.metrik_guncelle(plant_id, surum, {
        "test_accuracy": ozet["test_dogrulugu"], "weighted_f1": ozet["weighted_f1"],
        "group_based_test_accuracy": grup_dogrulugu}, registry_yolu)
    registry.alan_ekle(plant_id, surum, {"test_accuracy_ci95": ozet["test_dogrulugu_guven_araligi95"],
                                         "test_samples": ozet["test_goruntu_sayisi"]}, registry_yolu)
    lo, hi = ozet["test_dogrulugu_guven_araligi95"]
    log(f"Test görüntüsü: {ozet['test_goruntu_sayisi']} | Test doğruluğu: %{ozet['test_dogrulugu'] * 100:.2f} "
        f"(%95 güven aralığı: %{lo * 100:.1f}–%{hi * 100:.1f}) | Weighted F1: {ozet['weighted_f1']:.4f}")
    log(f"Grup bazlı test doğruluğu: %{grup_dogrulugu * 100:.2f} ({grup_sayisi} grup)")
    log(f"Eşik %{esik * 100:.0f}: otomatik sonuç {ozet['otomatik_sonuc_sayisi']} "
        f"(%{ozet['otomatik_sonuc_orani'] * 100:.1f}), otomatik doğruluk "
        f"%{(ozet['otomatik_sonuc_dogrulugu'] or 0) * 100:.2f}, incelemeye giden {ozet['incelemeye_giden']}, "
        f"otomatikten geçen yanlış {ozet['otomatikten_gecen_yanlis']}")
    if ozet["zayif_destekli_siniflar"]:
        log(f"UYARI: Test desteği 20'nin altındaki sınıflar (sonucu zayıf): {ozet['zayif_destekli_siniflar']}")
    for alan, fark in farklar.items():
        log(f"UYARI: registry'deki {alan}={fark['kayitli']:.4f}, yeni ölçüm={fark['yeni_olcum']:.4f} "
            "(kayıtlı değer korundu).")
    log(f"Raporlar: {klasor}")
    ozet["rapor_klasoru"] = str(klasor)
    ozet["registry_farklari"] = farklar
    return ozet


def kategori_ozeti_kayitli(plant_id: str, surum: str | None = None, registry_yolu=None, log=print) -> pd.DataFrame:
    """Daha ÖNCE ölçülmüş test tahminlerinden kategori özeti çıkarır.

    Model ve görüntüler çalıştırılmaz, test kümesine yeniden bakılmaz; yalnızca kayıtlı
    `04_model_test_sonuclari.csv` okunur.
    """
    kayit = registry.kayit_bul(plant_id, surum, registry_yolu)
    if not kayit.get("class_categories"):
        raise KayitDefteriHatasi(
            f"{plant_id}/{kayit['model_version']} kaydında sınıf kategorileri yok. Sınıf bilgisi dosyasına "
            "'kategoriler' bölümünü ekleyip kayda class_categories olarak işleyin.")
    klasor = registry.mutlak_yol(kayit["report_directory"])
    csv_yolu = klasor / "04_model_test_sonuclari.csv"
    if not csv_yolu.exists():
        raise KayitDefteriHatasi(f"Kayıtlı test sonucu bulunamadı: {csv_yolu}. Önce evaluate çalıştırılmalı.")
    tahmin_df = pd.read_csv(csv_yolu, encoding="utf-8-sig")
    siniflar = SinifBilgisi(list(kayit["class_names"]), list(kayit["turkish_class_names"]), kayit["class_categories"])
    tablo = evaluation.kategori_bazli_sonuclar(tahmin_df, siniflar)
    reporting.kategori_bazli_yaz(klasor, tablo)
    for r in tablo.itertuples():
        log(f"{r.kategori_adi:24s} destek {r.destek:3d} | tam sınıf doğru {r.tam_sinif_dogru:3d} "
            f"(%{r.tam_sinif_dogruluk * 100:.0f}) | TÜR doğru {r.tur_dogru:3d} (%{r.tur_dogruluk * 100:.0f})")
    log(f"Yazıldı: {klasor / '04_kategori_bazli_sonuclar.csv'}")
    return tablo


def dis_dogrulama_degerlendir(plant_id: str, surum: str | None = None, registry_yolu=None,
                              cihaz_tercihi: str = "auto", log=print) -> dict:
    """Model/eşik seçiminde HİÇ kullanılmayan, başka kaynaktan gelen kümede yalnızca raporlama yapar.

    Eğitim/doğrulama/test görüntülerine yakın (aynı nesnenin tekrarı olabilecek) dış görüntüler
    ayrıca işaretlenir ve 'temiz' sonuç onlar hariç hesaplanır.
    """
    kayit = registry.kayit_bul(plant_id, surum, registry_yolu)
    surum = kayit["model_version"]
    _, model_cfg, veri_cfg, siniflar, model_yolu = _model_ve_veri_ayari(kayit)
    if not veri_cfg.external_validation_csv:
        raise VeriGuvenligiHatasi(
            f"{plant_id} YAML'ında 'external_validation_csv' tanımlı değil. Dış doğrulama kümesi için "
            "python src/prepare_dataset.py --step export-external ile CSV üretin ve YAML'a ekleyin.")
    dis_yolu = veri_cfg.mutlak(veri_cfg.external_validation_csv)
    if not dis_yolu.exists():
        raise FileNotFoundError(f"Dış doğrulama CSV'si bulunamadı: {dis_yolu}")

    dis = yollari_coz(tabloyu_oku(dis_yolu), veri_cfg.raw_image_column)
    dis = etiketleri_coz(dis, veri_cfg, siniflar)
    eksik = [y for y in dis[veri_cfg.raw_image_column] if not Path(y).exists()]
    if eksik:
        raise VeriGuvenligiHatasi(f"{len(eksik)} dış doğrulama görüntüsü bulunamadı. Örnek: {eksik[0]}")
    if veri_cfg.group_column not in dis.columns:
        dis[veri_cfg.group_column] = [f"dis_{i}" for i in range(len(dis))]
    dis[veri_cfg.split_column] = "dis"
    dis = dis.reset_index(drop=True)

    # Eğitim/doğrulama/test ile yakınlık (sızıntı) denetimi
    ana = yollari_coz(bolum_tablosunu_yukle(veri_cfg, log=log), veri_cfg.raw_image_column)
    birlesik = pd.concat([ana[[veri_cfg.raw_image_column]].assign(_k="ana"),
                          dis[[veri_cfg.raw_image_column]].assign(_k="dis")], ignore_index=True)
    ciftler = benzerlik.bolumler_arasi_yakin_ciftler(
        birlesik, veri_cfg.raw_image_column, "_k", None, None,
        veri_cfg.near_duplicate_dhash_threshold, veri_cfg.near_duplicate_phash_threshold,
        veri_cfg.near_duplicate_embedding_threshold or None)
    yakin_dosyalar = set(ciftler["dosya_a"]) | set(ciftler["dosya_b"])
    dis["egitimle_yakin"] = dis[veri_cfg.raw_image_column].isin(yakin_dosyalar)

    hazirlama_cfg = replace(
        veri_cfg, preprocessing=model_cfg.preprocessing, image_size=model_cfg.image_size,
        prepared_image_directory=str(veri_cfg.hazir_klasor() / "dis_dogrulama"),
        model_input_csv=str(veri_cfg.hazir_klasor() / "dis_dogrulama" / "_yok.csv"))
    dis = goruntuleri_hazirla(dis, hazirlama_cfg, bolumler=("dis",), log=log)
    cikarim = _cikarim(kayit, model_cfg, hazirlama_cfg, siniflar, model_yolu, dis, cihaz_tercihi)

    esik = float(kayit["confidence_threshold"])
    deneysel = deneysel_sinif_indeksleri(siniflar.sinif_adlari, kayit.get("low_reliability_classes"))
    tahmin_df = evaluation.tahmin_tablosu_olustur(dis, cikarim.olasiliklar, cikarim.gercekler, siniflar, esik, deneysel)
    temiz = tahmin_df[~tahmin_df["egitimle_yakin"]]
    sinif_bazli = evaluation.sinif_bazli_sonuclar(tahmin_df, siniflar)
    sinif_bazli_temiz = evaluation.sinif_bazli_sonuclar(temiz, siniflar) if len(temiz) else sinif_bazli.iloc[0:0]

    def _ozet(df):
        if not len(df):
            return None
        dogru = int(df["dogru_tahmin"].sum())
        alt, ust = evaluation.wilson_araligi(dogru, len(df))
        oto = df["sonuc_turu"] == evaluation.OTOMATIK
        return {"goruntu_sayisi": int(len(df)), "dogruluk": dogru / len(df), "guven_araligi95": [alt, ust],
                "otomatik_sonuc_orani": float(oto.mean()),
                "otomatikten_gecen_yanlis": int((~df["dogru_tahmin"] & oto).sum())}

    ozet = {
        "plant_id": plant_id, "model_surumu": surum, "dis_dogrulama_csv": registry.goreli_yol(dis_yolu),
        "guven_esigi": esik,
        "tum_goruntuler": _ozet(tahmin_df),
        "egitimle_yakin_goruntu_sayisi": int(tahmin_df["egitimle_yakin"].sum()),
        "egitimle_yakin_haric_temiz": _ozet(temiz),
        "sinif_dagilimi": {siniflar.turkce_adlar[i]: int((tahmin_df["gercek_sinif_indeksi"] == i).sum())
                           for i in range(siniflar.sayi)},
        "uyari": ("Bu küme model/eşik seçiminde kullanılmaz; yalnızca raporlanır. Sınıf dağılımı dengesiz "
                  "olabilir: genel doğruluk yerine sınıf bazlı sonuçlara bakın."),
        "degerlendirme_zamani": datetime.now().isoformat(timespec="seconds"),
    }
    klasor = reporting.rapor_klasoru(veri_cfg, surum)
    reporting.csv_yaz(tahmin_df, klasor / "05_dis_dogrulama_sonuclari.csv")
    reporting.csv_yaz(sinif_bazli, klasor / "05_dis_dogrulama_sinif_bazli.csv")
    if len(sinif_bazli_temiz):
        reporting.csv_yaz(sinif_bazli_temiz, klasor / "05_dis_dogrulama_sinif_bazli_temiz.csv")
    reporting.json_yaz(ozet, klasor / "05_dis_dogrulama_ozeti.json")
    registry.alan_ekle(plant_id, surum, {"external_validation": {
        "n": ozet["tum_goruntuler"]["goruntu_sayisi"], "accuracy": ozet["tum_goruntuler"]["dogruluk"],
        "accuracy_ci95": ozet["tum_goruntuler"]["guven_araligi95"],
        "near_training_count": ozet["egitimle_yakin_goruntu_sayisi"],
        "classes": ozet["sinif_dagilimi"], "evaluated_at": ozet["degerlendirme_zamani"]}}, registry_yolu)

    t = ozet["tum_goruntuler"]
    log(f"Dış doğrulama: {t['goruntu_sayisi']} görüntü | doğruluk %{t['dogruluk'] * 100:.2f} "
        f"(%95 aralık %{t['guven_araligi95'][0] * 100:.1f}–%{t['guven_araligi95'][1] * 100:.1f}) | "
        f"eğitime yakın (sızıntı şüpheli): {ozet['egitimle_yakin_goruntu_sayisi']}")
    log(f"Sınıf dağılımı: {ozet['sinif_dagilimi']}")
    if ozet["egitimle_yakin_haric_temiz"]:
        c = ozet["egitimle_yakin_haric_temiz"]
        log(f"Temiz alt küme (yakınlar hariç): {c['goruntu_sayisi']} görüntü | doğruluk %{c['dogruluk'] * 100:.2f}")
    log(f"Raporlar: {klasor}")
    return ozet


def main(argv=None) -> int:
    konsolu_utf8_yap()
    ayrisici = argparse.ArgumentParser(description="Nihai test / dış doğrulama değerlendirmesi")
    ayrisici.add_argument("--plant", required=True)
    ayrisici.add_argument("--version", default=None, help="Model sürümü (varsayılan: aktif model)")
    ayrisici.add_argument("--yeniden-degerlendir", action="store_true",
                          help="Test sonucu zaten kayıtlıysa yine de çalıştır")
    ayrisici.add_argument("--dis-dogrulama", action="store_true",
                          help="Test yerine YAML'daki external_validation_csv kümesini raporla")
    ayrisici.add_argument("--kategori-ozeti", action="store_true",
                          help="Kayıtlı test sonuçlarından kategori bazlı özet üret (model/görüntü çalıştırılmaz)")
    ayrisici.add_argument("--registry", default=None)
    ayrisici.add_argument("--cpu", action="store_true")
    args = ayrisici.parse_args(argv)
    cihaz = "cpu" if args.cpu else "auto"
    try:
        if args.kategori_ozeti:
            kategori_ozeti_kayitli(args.plant, args.version, args.registry)
        elif args.dis_dogrulama:
            dis_dogrulama_degerlendir(args.plant, args.version, args.registry, cihaz)
        else:
            degerlendir(args.plant, args.version, args.yeniden_degerlendir, args.registry, cihaz)
    except (ProjeHatasi, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
