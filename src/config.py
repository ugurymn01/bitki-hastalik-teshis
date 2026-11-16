"""YAML ayar dosyalarını okuma, doğrulama ve sınıf bilgisi yükleme."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

from src.hatalar import YapilandirmaHatasi

PROJE_KOKU = Path(__file__).resolve().parents[1]
CONFIG_KLASORU = PROJE_KOKU / "configs"
DESTEKLENEN_MIMARILER = ("resnet18", "resnet34", "resnet50")
ROLLER = ("uzman", "router")

VARSAYILAN_ONISLEME = {
    "crop_leaf": True,
    "pad_to_square": True,
    "pad_color": [255, 255, 255],
    "leaf_saturation_threshold": 30,
    "leaf_margin_ratio": 0.08,
    "leaf_max_side": 600,
}
# Renk önemli olduğu için yalnızca yatay çevirme varsayılan olarak açıktır.
VARSAYILAN_ARTIRMA = {
    "horizontal_flip": True,
    "vertical_flip": False,
    "rotation_degrees": 0,
    "color_jitter": False,  # False veya {brightness, contrast, saturation, hue}
}
RENK_ARTIRMA_ANAHTARLARI = ("brightness", "contrast", "saturation", "hue")

ZORUNLU_ALANLAR = (
    "plant_id", "display_name", "split_csv", "raw_image_column", "label_column",
    "group_column", "split_column", "train_split_name", "validation_split_name",
    "test_split_name", "output_model_directory", "report_directory",
)


@dataclass
class Yapilandirma:
    # --- bitkiye özgü zorunlu alanlar ---
    plant_id: str
    display_name: str
    split_csv: str
    raw_image_column: str
    label_column: str
    group_column: str
    split_column: str
    train_split_name: str
    validation_split_name: str
    test_split_name: str
    output_model_directory: str
    report_directory: str
    # --- sınıf bilgisi: class_info_json veya satır içi classes ---
    class_info_json: Optional[str] = None
    classes: Optional[list] = None
    turkish_class_names: Optional[dict] = None
    # --- görüntü sütunu ve hazır görüntü klasörü ---
    prepared_image_column: str = "hazir_dosya_yolu"
    prepared_image_directory: Optional[str] = None
    model_input_csv: Optional[str] = None
    split_csv_parts: Optional[dict] = None
    # --- model ve eğitim ---
    model_architecture: str = "resnet18"
    pretrained: bool = True
    dropout: float = 0.30
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0  # Windows/Jupyter uyumu için varsayılan 0
    stage1_epochs: int = 8
    fine_tune_epochs: int = 15
    early_stopping_patience: int = 5
    stage1_early_stopping_patience: Optional[int] = None  # None: early_stopping_patience
    stage1_learning_rate: float = 1e-3
    backbone_learning_rate: float = 1e-4
    classifier_learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0  # 0: kapalı
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    stage1_scheduler_patience: int = 1
    use_class_weights: bool = False
    freeze_batchnorm: bool = False
    mixed_precision: bool = False  # yalnızca CUDA'da etkindir
    deterministic: bool = False
    stage1_checkpoint: Optional[str] = None
    retrain_stage1: bool = False
    random_seed: int = 42
    # --- güven eşiği ---
    confidence_threshold: float = 0.70
    confidence_threshold_mode: str = "validation"  # validation | fixed
    threshold_target_accuracy: float = 0.95
    threshold_min_auto_rate: float = 0.50
    # --- görüntü dönüşümleri ---
    preprocessing: dict = field(default_factory=dict)
    augmentation: dict = field(default_factory=dict)
    # --- bölme sonrası bağımsız yakın-komşu (sızıntı) kontrolü ---
    near_duplicate_policy: str = "warn"  # warn | error | off
    near_duplicate_dhash_threshold: int = 8
    near_duplicate_phash_threshold: int = 12
    near_duplicate_embedding_threshold: float = 0.0  # 0 = kapalı; veri setine göre kalibre edilmeli
    # --- model seçiminde KULLANILMAYAN, yalnız raporlanan dış doğrulama kümesi (isteğe bağlı) ---
    external_validation_csv: Optional[str] = None
    # --- az örnekli (güvenilmez) sınıflar: bu sınıflardan biri tahmin edilirse karar HER ZAMAN "incelemeye yönlendirildi" ---
    low_reliability_classes: Optional[list] = None  # sınıf kimlikleri (class_info_json'daki sinif_listesi)
    # --- diğer ---
    role: str = "uzman"
    router: Optional[dict] = None
    hazirlik: Optional[dict] = None  # veri hazırlama kararları (prepare_dataset.py --config bunu okur)
    registry_path: str = "model_registry.json"
    notes: str = ""

    def __post_init__(self) -> None:
        self.kaynak_yolu: Optional[Path] = None
        self._birlestir_ve_dogrula()

    # ---------- doğrulama ----------
    def _birlestir_ve_dogrula(self) -> None:
        hatalar: list[str] = []

        self.preprocessing = self._ic_ice_birlestir(
            "preprocessing", VARSAYILAN_ONISLEME, self.preprocessing, hatalar)
        self.augmentation = self._ic_ice_birlestir(
            "augmentation", VARSAYILAN_ARTIRMA, self.augmentation, hatalar)

        for ad in ("plant_id", "display_name", "split_csv", "raw_image_column", "label_column",
                   "group_column", "split_column", "train_split_name", "validation_split_name",
                   "test_split_name", "output_model_directory", "report_directory",
                   "prepared_image_column"):
            deger = getattr(self, ad)
            if not isinstance(deger, str) or not deger.strip():
                hatalar.append(f"'{ad}' boş olmayan bir metin olmalı.")

        if isinstance(self.plant_id, str) and not re.fullmatch(r"[a-z0-9_]+", self.plant_id):
            hatalar.append("'plant_id' yalnızca küçük harf, rakam ve alt çizgi içermeli (örn. domates).")

        bolumler = [self.train_split_name, self.validation_split_name, self.test_split_name]
        if len(set(bolumler)) != 3:
            hatalar.append("Eğitim, doğrulama ve test bölüm adları birbirinden farklı olmalı.")

        if self.model_architecture not in DESTEKLENEN_MIMARILER:
            hatalar.append(f"'model_architecture' desteklenmiyor: {self.model_architecture!r}; "
                           f"desteklenenler: {', '.join(DESTEKLENEN_MIMARILER)}")
        if self.role not in ROLLER:
            hatalar.append(f"'role' şunlardan biri olmalı: {', '.join(ROLLER)}")
        if self.confidence_threshold_mode not in ("validation", "fixed"):
            hatalar.append("'confidence_threshold_mode' validation veya fixed olmalı.")
        if self.near_duplicate_policy not in ("warn", "error", "off"):
            hatalar.append("'near_duplicate_policy' warn, error veya off olmalı.")

        for ad in ("pretrained", "use_class_weights", "retrain_stage1", "freeze_batchnorm",
                   "mixed_precision", "deterministic"):
            if not isinstance(getattr(self, ad), bool):
                hatalar.append(f"'{ad}' true/false olmalı.")

        self._sayi_kontrol("image_size", int, 16, None, hatalar)
        self._sayi_kontrol("batch_size", int, 1, None, hatalar)
        self._sayi_kontrol("num_workers", int, 0, None, hatalar)
        self._sayi_kontrol("stage1_epochs", int, 0, None, hatalar)
        self._sayi_kontrol("fine_tune_epochs", int, 1, None, hatalar)
        self._sayi_kontrol("early_stopping_patience", int, 1, None, hatalar)
        if self.stage1_early_stopping_patience is None:
            self.stage1_early_stopping_patience = self.early_stopping_patience
        else:
            self._sayi_kontrol("stage1_early_stopping_patience", int, 1, None, hatalar)
        self._sayi_kontrol("scheduler_patience", int, 0, None, hatalar)
        self._sayi_kontrol("stage1_scheduler_patience", int, 0, None, hatalar)
        self._sayi_kontrol("random_seed", int, 0, None, hatalar)
        self._sayi_kontrol("near_duplicate_dhash_threshold", int, 0, 64, hatalar)
        self._sayi_kontrol("near_duplicate_phash_threshold", int, 0, 64, hatalar)
        self._sayi_kontrol("near_duplicate_embedding_threshold", float, 0.0, 1.0, hatalar)
        for ad in ("stage1_learning_rate", "backbone_learning_rate", "classifier_learning_rate"):
            self._sayi_kontrol(ad, float, 0.0, None, hatalar, alt_acik=True)
        self._sayi_kontrol("grad_clip_norm", float, 0.0, None, hatalar)
        self._sayi_kontrol("weight_decay", float, 0.0, None, hatalar)
        self._sayi_kontrol("dropout", float, 0.0, 1.0, hatalar, ust_acik=True)
        self._sayi_kontrol("scheduler_factor", float, 0.0, 1.0, hatalar, alt_acik=True, ust_acik=True)
        self._sayi_kontrol("confidence_threshold", float, 0.0, 1.0, hatalar, alt_acik=True)
        self._sayi_kontrol("threshold_target_accuracy", float, 0.0, 1.0, hatalar, alt_acik=True)
        self._sayi_kontrol("threshold_min_auto_rate", float, 0.0, 1.0, hatalar)

        if self.low_reliability_classes is not None:
            if (not isinstance(self.low_reliability_classes, list)
                    or not all(isinstance(x, str) and x for x in self.low_reliability_classes)
                    or len(set(self.low_reliability_classes)) != len(self.low_reliability_classes)):
                hatalar.append("'low_reliability_classes' benzersiz sınıf kimliklerinden oluşan bir liste olmalı.")

        if self.hazirlik is not None:
            try:
                self.hazirlik = hazirlik_dogrula(self.hazirlik)
            except YapilandirmaHatasi as hata:
                hatalar.append(str(hata))

        if self.class_info_json is None and not self.classes:
            hatalar.append("Sınıf bilgisi için 'class_info_json' (veya satır içi 'classes') gerekli.")
        if self.classes is not None:
            if (not isinstance(self.classes, list) or len(self.classes) < 2
                    or len(set(self.classes)) != len(self.classes)):
                hatalar.append("'classes' en az 2 benzersiz sınıf adı içeren bir liste olmalı.")
        if self.split_csv_parts is not None:
            if not isinstance(self.split_csv_parts, dict):
                hatalar.append("'split_csv_parts' {bölüm_adı: csv_yolu} sözlüğü olmalı.")
            else:
                gecersiz = set(self.split_csv_parts) - set(bolumler)
                if gecersiz:
                    hatalar.append("'split_csv_parts' anahtarları bölüm adlarıyla eşleşmeli; "
                                   f"geçersiz: {sorted(gecersiz)}")

        if hatalar:
            kaynak = f" ({self.plant_id})" if isinstance(self.plant_id, str) else ""
            raise YapilandirmaHatasi(
                f"Yapılandırma geçersiz{kaynak}:\n  - " + "\n  - ".join(hatalar))

    @staticmethod
    def _ic_ice_birlestir(ad, varsayilan, gelen, hatalar) -> dict:
        if gelen is None:
            gelen = {}
        if not isinstance(gelen, dict):
            hatalar.append(f"'{ad}' bir sözlük olmalı.")
            return copy.deepcopy(varsayilan)
        bilinmeyen = set(gelen) - set(varsayilan)
        if bilinmeyen:
            hatalar.append(f"'{ad}' içinde bilinmeyen anahtarlar: {sorted(bilinmeyen)}")
        sonuc = copy.deepcopy(varsayilan)
        sonuc.update({k: v for k, v in gelen.items() if k in varsayilan})
        if ad == "augmentation":
            cj = sonuc["color_jitter"]
            if cj is None:
                sonuc["color_jitter"] = False
            elif cj is not False and not isinstance(cj, dict):
                hatalar.append("'augmentation.color_jitter' false veya "
                               "{brightness, contrast, saturation, hue} sözlüğü olmalı.")
            elif isinstance(cj, dict) and set(cj) - set(RENK_ARTIRMA_ANAHTARLARI):
                hatalar.append("'color_jitter' içinde bilinmeyen anahtarlar: "
                               f"{sorted(set(cj) - set(RENK_ARTIRMA_ANAHTARLARI))}")
        return sonuc

    def _sayi_kontrol(self, ad, tur, alt, ust, hatalar, alt_acik=False, ust_acik=False) -> None:
        deger = getattr(self, ad)
        if isinstance(deger, bool):
            hatalar.append(f"'{ad}' sayı olmalı.")
            return
        try:
            if tur is int:
                if isinstance(deger, float) and not deger.is_integer():
                    raise ValueError
                sayi = int(deger)
            else:
                sayi = float(deger)  # YAML'da "1e-3" metin gelirse de kabul eder
        except (TypeError, ValueError):
            hatalar.append(f"'{ad}' {'tam sayı' if tur is int else 'sayı'} olmalı (bulunan: {deger!r}).")
            return
        setattr(self, ad, sayi)
        if alt is not None and (sayi < alt or (alt_acik and sayi == alt)):
            hatalar.append(f"'{ad}' {'>' if alt_acik else '>='} {alt} olmalı (bulunan: {sayi}).")
        if ust is not None and (sayi > ust or (ust_acik and sayi == ust)):
            hatalar.append(f"'{ad}' {'<' if ust_acik else '<='} {ust} olmalı (bulunan: {sayi}).")

    # ---------- yol yardımcıları ----------
    @staticmethod
    def mutlak(yol: str | Path) -> Path:
        yol = Path(yol)
        return yol if yol.is_absolute() else PROJE_KOKU / yol

    def hazir_klasor(self) -> Path:
        return self.mutlak(self.prepared_image_directory
                           or f"veri/islenmis/{self.plant_id}/hazir_goruntuler")

    def model_girdi_csv_yolu(self) -> Path:
        if self.model_input_csv:
            return self.mutlak(self.model_input_csv)
        # Varsayılan: hazır görüntü klasörünün yanında (testlerde geçici klasörde kalır).
        return self.hazir_klasor().parent / f"{self.plant_id}_model_girdileri.csv"

    def model_klasoru(self) -> Path:
        return self.mutlak(self.output_model_directory)

    def rapor_klasoru(self) -> Path:
        return self.mutlak(self.report_directory)

    def registry_yolu(self) -> Path:
        return self.mutlak(self.registry_path)

    def sozluk(self) -> dict:
        return asdict(self)

    def ozet_kodu(self) -> str:
        """Ayarın içeriğine bağlı kısa özet; 'değişen config' tespiti için kullanılır."""
        sozluk = {k: v for k, v in self.sozluk().items() if k != "hazirlik"}  # hazırlık eğitimi etkilemez
        metin = json.dumps(sozluk, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(metin.encode("utf-8")).hexdigest()[:16]

    def goreli_yol(self) -> Optional[str]:
        if self.kaynak_yolu is None:
            return None
        try:
            return self.kaynak_yolu.resolve().relative_to(PROJE_KOKU).as_posix()
        except ValueError:
            return str(self.kaynak_yolu)


# Sorun türü başlıkları (kategori). Yazım hatası olmasın diye yalnızca bu dört değere izin verilir.
KATEGORILER = {
    "saglikli": "Sağlıklı",
    "zararli": "Zararlı (böcek/akar)",
    "besin_eksikligi": "Besin eksikliği",
    "hastalik": "Hastalık",
}


@dataclass
class SinifBilgisi:
    sinif_adlari: list
    turkce_adlar: list
    kategoriler: Optional[list] = None  # sinif_adlari ile aynı sırada kategori kimlikleri (isteğe bağlı)

    @property
    def sayi(self) -> int:
        return len(self.sinif_adlari)


def yapilandirma_olustur(ham: dict, kaynak: str = "", zorunlu_kontrol: bool = True) -> Yapilandirma:
    """Sözlükten Yapılandirma üretir (YAML ve checkpoint içindeki ayarlar için ortak)."""
    if not isinstance(ham, dict):
        raise YapilandirmaHatasi(f"Yapılandırma bir sözlük olmalı. Kaynak: {kaynak}")
    bilinen = {f.name for f in fields(Yapilandirma)}
    bilinmeyen = sorted(set(ham) - bilinen)
    if bilinmeyen:
        raise YapilandirmaHatasi(
            f"Bilinmeyen ayar anahtarları: {bilinmeyen}. Yazım hatası olabilir. Kaynak: {kaynak}")
    eksik = [ad for ad in ZORUNLU_ALANLAR if ad not in ham]
    if eksik and zorunlu_kontrol:
        raise YapilandirmaHatasi(f"Zorunlu ayarlar eksik: {eksik}. Kaynak: {kaynak}")
    return Yapilandirma(**ham)


def yukle(yol: str | Path) -> Yapilandirma:
    """YAML dosyasını okur. Göreli yollar proje köküne göre çözülür."""
    dosya = Path(yol)
    if not dosya.is_absolute() and not dosya.exists():
        dosya = PROJE_KOKU / dosya
    if not dosya.exists():
        raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {yol}")
    try:
        with open(dosya, "r", encoding="utf-8") as f:
            ham = yaml.safe_load(f)
    except yaml.YAMLError as hata:
        raise YapilandirmaHatasi(f"YAML okunamadı ({dosya}): {hata}") from hata
    cfg = yapilandirma_olustur(ham, kaynak=str(dosya))
    cfg.kaynak_yolu = dosya
    return cfg


def bitki_config_yolu(plant_id: str) -> Path:
    return CONFIG_KLASORU / f"{plant_id}.yaml"


def config_dosyalarini_bul(klasor: Path | None = None) -> list[Path]:
    return sorted((klasor or CONFIG_KLASORU).glob("*.yaml"))


def sinif_bilgisi_yukle(cfg: Yapilandirma) -> SinifBilgisi:
    """class_info_json (sinif_listesi + turkce_sinif_adlari) veya satır içi classes kullanır."""
    if cfg.classes:
        adlar = list(cfg.classes)
        turkce = cfg.turkish_class_names or {}
    else:
        yol = cfg.mutlak(cfg.class_info_json)
        if not yol.exists():
            raise FileNotFoundError(f"Sınıf bilgisi dosyası bulunamadı: {yol}")
        with open(yol, "r", encoding="utf-8-sig") as f:
            bilgi = json.load(f)
        if "sinif_listesi" not in bilgi:
            raise YapilandirmaHatasi(f"{yol} içinde 'sinif_listesi' yok.")
        adlar = list(bilgi["sinif_listesi"])
        turkce = bilgi.get("turkce_sinif_adlari", {})
    if len(adlar) < 2 or len(set(adlar)) != len(adlar):
        raise YapilandirmaHatasi("Sınıf listesi en az 2 benzersiz sınıf içermeli.")
    eksik = [ad for ad in adlar if ad not in turkce]
    if eksik:
        raise YapilandirmaHatasi(f"Şu sınıflar için Türkçe ad tanımlı değil: {eksik}")
    kategoriler = None
    if not cfg.classes and bilgi.get("kategoriler"):
        kategoriler = kategorileri_dogrula(adlar, bilgi["kategoriler"])
    return SinifBilgisi(adlar, [turkce[ad] for ad in adlar], kategoriler)


def deneysel_sinif_indeksleri(sinif_adlari: list, deneysel: list | None) -> list[int]:
    """Deneysel (az örnekli) sınıf kimliklerini indekse çevirir; tanımsız kimlik varsa açık hata verir."""
    if not deneysel:
        return []
    bilinmeyen = [x for x in deneysel if x not in sinif_adlari]
    if bilinmeyen:
        raise YapilandirmaHatasi(
            f"'low_reliability_classes' içinde tanımsız sınıflar var: {bilinmeyen}. Geçerli sınıflar: {list(sinif_adlari)}")
    return [sinif_adlari.index(x) for x in deneysel]


def kategorileri_dogrula(sinif_adlari: list, kategoriler: dict) -> list:
    """{sinif_kimligi: kategori} sözlüğünü sinif_adlari sırasında listeye çevirir; hatalıysa açık hata verir."""
    if not isinstance(kategoriler, dict):
        raise YapilandirmaHatasi("'kategoriler' {sinif_kimligi: kategori} sözlüğü olmalı.")
    bilinmeyen = [k for k in kategoriler if k not in sinif_adlari]
    eksik = [s for s in sinif_adlari if s not in kategoriler]
    gecersiz = sorted({v for v in kategoriler.values() if v not in KATEGORILER})
    hatalar = []
    if bilinmeyen:
        hatalar.append(f"tanımsız sınıf kimlikleri: {bilinmeyen}")
    if eksik:
        hatalar.append(f"kategorisi yazılmamış sınıflar: {eksik} (kategori yazılırsa HER sınıf için yazılmalı)")
    if gecersiz:
        hatalar.append(f"geçersiz kategori değerleri: {gecersiz}; geçerli olanlar: {list(KATEGORILER)}")
    if hatalar:
        raise YapilandirmaHatasi("Sınıf bilgisi 'kategoriler' bölümü hatalı: " + "; ".join(hatalar))
    return [kategoriler[s] for s in sinif_adlari]


HAZIRLIK_ANAHTARLARI = ("source", "class_prefix", "extensions", "exact_size", "min_edge", "exclude_classes",
                        "similarity", "exclude_label_conflicts", "split_suffix", "external_suffix", "notlar")
HAZIRLIK_BENZERLIK_ANAHTARLARI = ("dhash", "phash", "embedding")


def hazirlik_dogrula(h: dict) -> dict:
    """YAML'daki `hazirlik` bölümünü doğrular; tanımsız anahtar veya yanlış değer varsa açık hata verir."""
    if not isinstance(h, dict):
        raise YapilandirmaHatasi("'hazirlik' bir sözlük olmalı.")
    hatalar = []
    bilinmeyen = sorted(set(h) - set(HAZIRLIK_ANAHTARLARI))
    if bilinmeyen:
        hatalar.append(f"bilinmeyen anahtarlar: {bilinmeyen} (geçerliler: {list(HAZIRLIK_ANAHTARLARI)})")
    for ad in ("source", "class_prefix", "split_suffix", "external_suffix", "notlar"):
        if ad in h and h[ad] is not None and not isinstance(h[ad], str):
            hatalar.append(f"'{ad}' metin olmalı")
    if h.get("extensions") is not None and not (isinstance(h["extensions"], list)
                                                  and all(isinstance(x, str) for x in h["extensions"])):
        hatalar.append("'extensions' metin listesi olmalı (örn. [.jpg, .png])")
    if h.get("exclude_classes") is not None and not (isinstance(h["exclude_classes"], list)
                                                       and all(isinstance(x, str) for x in h["exclude_classes"])):
        hatalar.append("'exclude_classes' metin listesi olmalı")
    if h.get("exact_size") is not None and not (isinstance(h["exact_size"], str)
                                                  and re.fullmatch(r"\d+[xX]\d+", h["exact_size"])):
        hatalar.append("'exact_size' GENxYUK biçiminde olmalı (örn. 256x256)")
    if h.get("min_edge") is not None and (isinstance(h["min_edge"], bool) or not isinstance(h["min_edge"], int)
                                           or h["min_edge"] < 0):
        hatalar.append("'min_edge' 0 veya daha büyük bir tam sayı olmalı")
    if h.get("exclude_label_conflicts") is not None and not isinstance(h["exclude_label_conflicts"], bool):
        hatalar.append("'exclude_label_conflicts' true/false olmalı")
    if h.get("similarity") is not None:
        s = h["similarity"]
        if not isinstance(s, dict):
            hatalar.append("'similarity' bir sözlük olmalı ({dhash, phash, embedding})")
        else:
            kotu = sorted(set(s) - set(HAZIRLIK_BENZERLIK_ANAHTARLARI))
            if kotu:
                hatalar.append(f"'similarity' içinde bilinmeyen anahtarlar: {kotu}")
            for ad in ("dhash", "phash"):
                if ad in s and (isinstance(s[ad], bool) or not isinstance(s[ad], int) or not 0 <= s[ad] <= 64):
                    hatalar.append(f"similarity.{ad} 0-64 arası tam sayı olmalı")
            if "embedding" in s and (isinstance(s["embedding"], bool) or not isinstance(s["embedding"], (int, float))
                                     or not 0 <= s["embedding"] <= 1):
                hatalar.append("similarity.embedding 0-1 arası sayı olmalı (0 = kapalı)")
    if hatalar:
        raise YapilandirmaHatasi("'hazirlik' bölümü geçersiz: " + "; ".join(hatalar))
    return dict(h)
