"""Yaprak teşhis demosu (Streamlit). Araştırma prototipidir; uzman yerine geçmez.

Çalıştırma (proje klasöründen):
    .venv\\Scripts\\python.exe -m streamlit run uygulama\\demo.py

Akış: kullanıcı bitkiyi seçer -> fotoğraf yükler ya da ekran görüntüsünü yapıştırır -> o bitkinin uzman modeli tahmin eder
(src/predict.py) -> sonuç üç durumdan biri olur: emin / sınırda / emin değilim -> bilgi tabanında
(bilgi_tabani/bilgi_tabani.csv) satır varsa gösterilir.
Bilgi tabanındaki öneriler elle ve kaynaklı yazılmalıdır; burada hiçbir tarımsal bilgi uydurulmaz.
"""
import base64
import html
import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))

from src.predict import tahmin_et  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_secimi  # noqa: E402

BILGI_TABANI = KOK / "bilgi_tabani" / "bilgi_tabani.csv"
# Güven eşiği geçilse bile eşiğe bu kadar (0-1) yakınsa sonuç "sınırda" sayılır; karar mantığı (predict.py) değişmez.
SINIR_MARJI = 0.10
# Panodan (ör. Win+Shift+S ekran görüntüsü) yapıştırma: Streamlit'in yükleme alanı yapıştırmayı desteklemiyor
YAPISTIR = components.declare_component("yapistir", path=str(KOK / "uygulama" / "yapistir"))

# Bu projede ölçülen, bitkiye özgü sınırlamalar (SONUCLARI_OKUMA_REHBERI.md ile aynı)
BITKI_NOTU = {
    "mango": "Yüksek doğruluk büyük ölçüde tek günlük çekimden geliyor; farklı günlerde çekilmiş fotoğraflarda "
             "doğruluk yaklaşık %43'e düştü.",
    "zeytin": "Fotoğraflar farklı kaynaklardan geldiği için model kaynağın tarzını da öğrenmiş olabilir; "
              "telefon fotoğrafında sonuç düşebilir.",
    "cilek": "Fotoğraflar farklı kaynaklardan geldiği için model kaynağın tarzını da öğrenmiş olabilir; "
             "telefon fotoğrafında sonuç düşebilir.",
    "cay": "Fotoğraflar sade, beyaz arka planda çekildi; doğal arka planda başarı garanti değil.",
}

LOGO = ('<svg class="logo" viewBox="0 0 32 32" width="44" height="44" aria-hidden="true">'
        '<path d="M5 27C5 12 14 4 28 4c0 14-8 23-23 23z" fill="#1F4D33"/>'
        '<path d="M5 27L20 12" stroke="#F1F4EE" stroke-width="1.8" fill="none" stroke-linecap="round"/></svg>')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap');
:root{--yesil:#1F4D33;--kagit:#F1F4EE;--murekkep:#17261D;--amber:#B8780A;--tugla:#8A3B2E;--cizgi:#CBD5C6;--soluk:#5D6E62;--ray:#E3EADF;}
html,body,[class*="st-"],.stApp{font-family:'Instrument Sans',system-ui,sans-serif;}
h1,h2,h3,.baslik{font-family:'Bricolage Grotesque','Instrument Sans',system-ui,sans-serif!important;letter-spacing:-0.01em;}
[data-testid="stIconMaterial"]{font-family:'Material Symbols Rounded'!important;}
#MainMenu,footer,header[data-testid="stHeader"],[data-testid="stAppDeployButton"],.stDeployButton{display:none!important;}
.block-container{max-width:1080px;padding-top:2.4rem;}
.ust{display:flex;gap:1rem;align-items:center;margin-bottom:1.6rem;}
.ust h1{font-size:2.2rem;margin:0;padding:0;color:var(--yesil);line-height:1.1;}
.ust p{max-width:58ch;color:var(--soluk);margin:.25rem 0 0 0;}
.rozet{display:inline-block;padding:.15rem .6rem;border-radius:99px;font-size:.82rem;font-weight:600;margin-right:.5rem;}
.rozet.aktif{background:var(--yesil);color:#fff;}
.rozet.deneysel{background:#F3E4C0;color:#6B4505;}
.dogruluk{color:var(--soluk);font-size:.9rem;}
[data-testid="stImage"] img{border-radius:14px;max-height:400px;object-fit:contain;background:var(--ray);}
[data-testid="stFileUploaderDropzone"]{border-radius:12px;}
.panel{background:#fff;border:1px solid var(--cizgi);border-radius:16px;padding:1.4rem 1.5rem 1.2rem 1.5rem;}
.panel.emin{--d:var(--yesil);} .panel.sinirda{--d:var(--amber);} .panel.emindegil{--d:var(--tugla);}
.karar{font-family:'Bricolage Grotesque',sans-serif;font-size:1.85rem;line-height:1.15;margin:0 0 .35rem 0;
  color:var(--murekkep);border-left:6px solid var(--d);padding-left:.8rem;}
.altmetin{color:var(--soluk);margin:0 0 1.3rem .95rem;max-width:56ch;}
.satir{display:grid;grid-template-columns:minmax(120px,38%) 1fr 3.4rem;gap:.6rem;align-items:center;margin:.45rem 0;font-size:.95rem;}
.ray{position:relative;height:14px;background:var(--ray);border-radius:7px;}
.dolgu{height:100%;background:#9DB0A2;border-radius:7px;animation:buyu .7s ease-out;}
.dolgu.ilk{background:var(--d);}
.esik{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--murekkep);}
.yuzde{text-align:right;font-variant-numeric:tabular-nums;}
.aciklama{font-size:.84rem;color:var(--soluk);margin-top:.7rem;}
.aciklama b{color:var(--murekkep);}
.uyari{background:#F8EBCB;border-left:4px solid var(--amber);padding:.6rem .8rem;border-radius:6px;margin:.8rem 0;font-size:.92rem;}
.baslangic h3{margin:0 0 .6rem 0;font-size:1.3rem;}
.baslangic ul{margin:0 0 .8rem 1.1rem;padding:0;color:var(--soluk);line-height:1.6;}
.baslangic .hazir{color:var(--yesil);font-weight:600;font-size:.9rem;}
.oneri-yok{border:1.5px dashed var(--cizgi);border-radius:12px;padding:1.1rem 1.3rem;color:var(--soluk);margin-top:.4rem;}
.altbilgi{margin-top:2.5rem;color:var(--soluk);font-size:.85rem;border-top:1px solid var(--cizgi);padding-top:.8rem;}
@keyframes buyu{from{width:0;}}
@media (prefers-reduced-motion:reduce){.dolgu{animation:none;}}
</style>
"""


@st.cache_data
def modelleri_oku():
    """Her bitki için tek model seçer: aktif varsa o, yoksa en yeni aday. Deney ve augmentation sürümleri hariç."""
    kayit = json.loads((KOK / "model_registry.json").read_text(encoding="utf-8"))
    secim = model_secimi.sec(kayit["models"])
    cikti = {}
    for pid, m in secim.items():
        ad = pid.replace("_", " ").title()
        try:
            yol = KOK / m["config_path"]
            ad = yaml.safe_load(yol.read_text(encoding="utf-8")).get("display_name", ad)
        except Exception:  # noqa: BLE001  (ad bulunamazsa kimlikten üretilen ad kalır)
            pass
        cikti[pid] = {"ad": ad, "surum": m["model_version"], "durum": m["status"],
                      "test_dogrulugu": m.get("test_accuracy"), "test_sayisi": m.get("test_samples")}
    return dict(sorted(cikti.items(), key=lambda kv: kv[1]["ad"]))


def bilgi_satiri(plant_id, sinif_adi):
    if not BILGI_TABANI.exists():
        return None
    tablo = pd.read_csv(BILGI_TABANI, encoding="utf-8-sig").fillna("")
    sec = tablo[(tablo["bitki_id"] == plant_id) & (tablo["sinif_adi"] == sinif_adi)]
    return None if sec.empty else sec.iloc[0].to_dict()


def durum_belirle(sonuc):
    """'emin' | 'sinirda' | 'emindegil'. Karar (predict.py'deki otomatik/inceleme) aynen korunur, yalnızca sınır uyarısı eklenir."""
    if not sonuc["otomatik"]:
        return "emindegil"
    return "sinirda" if sonuc["guven"] - sonuc["guven_esigi"] < SINIR_MARJI else "emin"


def sonuc_paneli(sonuc, durum, en_cok=5):
    guven, esik = sonuc["guven"] * 100, sonuc["guven_esigi"] * 100
    tahmin = html.escape(sonuc["tahmin"])
    if durum == "emin":
        baslik, alt = tahmin, f"Model bu sonuçtan emin (güven %{guven:.0f})."
    elif durum == "sinirda":
        baslik = f"Büyük olasılıkla {tahmin}"
        alt = (f"Güven %{guven:.0f}, karar eşiğinin (%{esik:.0f}) çok az üstünde. Yaprağı farklı bir açıdan çekip "
               "yeniden deneyin ya da bir uzmana gösterin.")
    else:
        baslik = "Emin değilim"
        alt = f"En olası: {tahmin} (%{guven:.0f}). Bu fotoğrafı bir uzmana gösterin."

    satirlar = []
    for sira, (ad, p) in enumerate(list(sonuc["olasiliklar"].items())[:en_cok]):
        satirlar.append(
            f'<div class="satir"><span>{html.escape(ad)}</span>'
            f'<div class="ray"><div class="dolgu{" ilk" if sira == 0 else ""}" style="width:{p * 100:.1f}%"></div>'
            f'<i class="esik" style="left:{esik:.0f}%"></i></div>'
            f'<span class="yuzde">%{p * 100:.0f}</span></div>')
    aciklama = (f'<div class="aciklama"><b>|</b> işareti modelin karar eşiği (%{esik:.0f}). Birinci çubuk bu işareti '
                'geçmezse model "emin değilim" der.</div>')
    return (f'<div class="panel {durum}"><div class="karar">{baslik}</div><p class="altmetin">{alt}</p>'
            f'{"".join(satirlar)}{aciklama}</div>')


def main():
    st.set_page_config(page_title="Yaprak teşhis", page_icon="🌿", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="ust">{LOGO}<div><h1>Yaprak teşhis</h1>'
                '<p>Bitkiyi seçin, yaprağın fotoğrafını yükleyin. Model olası hastalığı ve ne kadar emin olduğunu gösterir.</p>'
                '</div></div>', unsafe_allow_html=True)

    modeller = modelleri_oku()
    sol, sag = st.columns([5, 6], gap="large")

    with sol:
        pid = st.selectbox("Bitki", list(modeller), format_func=lambda k: modeller[k]["ad"])
        m = modeller[pid]
        aktif = m["durum"] == "aktif"
        dogruluk = f"test doğruluğu %{m['test_dogrulugu'] * 100:.0f}" if m["test_dogrulugu"] is not None else ""
        st.markdown(f'<span class="rozet {"aktif" if aktif else "deneysel"}">{"Aktif model" if aktif else "Deneysel model"}</span>'
                    f'<span class="dogruluk">{dogruluk}</span>', unsafe_allow_html=True)
        if BITKI_NOTU.get(pid):
            st.markdown(f'<div class="uyari">{html.escape(BITKI_NOTU[pid])}</div>', unsafe_allow_html=True)
        yuklenen = st.file_uploader("Yaprak fotoğrafı", type=["jpg", "jpeg", "png"])
        yapistirilan = YAPISTIR(key="yapistir", default=None)
        goruntu = None  # (bayt, uzantı); dosya yüklendiyse o, yoksa yapıştırılan kullanılır
        if yuklenen:
            goruntu = (yuklenen.getvalue(), Path(yuklenen.name).suffix or ".jpg")
        elif yapistirilan and yapistirilan.get("veri") and yapistirilan["id"] != st.session_state.get("yoksay_id"):
            goruntu = (base64.b64decode(yapistirilan["veri"].split(",", 1)[1]), ".jpg")
            if st.button("Yapıştırılan görüntüyü kaldır"):
                st.session_state["yoksay_id"] = yapistirilan["id"]
                st.rerun()
        if goruntu:
            st.image(ImageOps.exif_transpose(Image.open(io.BytesIO(goruntu[0]))), width="stretch")

    with sag:
        if goruntu is None:
            st.markdown(
                '<div class="panel baslangic"><h3>Başlamak için</h3><ul>'
                '<li>Yaprağı tek başına çekin, çerçeveyi yaprak doldursun.</li>'
                '<li>Düz bir arka plan ve gün ışığı en iyi sonucu verir.</li>'
                '<li>Telefondan ya da bilgisayardan ekran görüntüsünü doğrudan yapıştırabilirsiniz.</li></ul>'
                f'<span class="hazir">{len(modeller)} bitki için model hazır.</span></div>', unsafe_allow_html=True)
        else:
            with tempfile.NamedTemporaryFile(suffix=goruntu[1], delete=False) as t:
                t.write(goruntu[0])
                gecici = Path(t.name)
            try:
                with st.spinner("Model bakıyor..."):
                    sonuc = tahmin_et(pid, gecici, m["surum"])
            except Exception as hata:  # noqa: BLE001
                st.error(f"Tahmin yapılamadı: {hata}")
                return
            finally:
                gecici.unlink(missing_ok=True)

            st.markdown(sonuc_paneli(sonuc, durum_belirle(sonuc)), unsafe_allow_html=True)
            if sonuc.get("uyari"):
                st.markdown(f'<div class="uyari">{html.escape(sonuc["uyari"])}</div>', unsafe_allow_html=True)


            durum = durum_belirle(sonuc)

            st.caption(
                "Model güven skoru, teşhisin doğru olduğunu garanti etmez."
            )


            durum = durum_belirle(sonuc)


            st.subheader("Bakım önerisi")

            if durum == "emindegil":
                st.warning(
                    "Model güvenilir bir tahmin oluşturamadı. "
                    "Bir ziraat uzmanına danışın."
                )

            elif durum == "sinirda":
                st.warning(
                    "Tahmin karar eşiğine yakın. "
                    "Yaprağı farklı bir açıdan tekrar fotoğraflayın."
                )

            elif not aktif:
                st.warning(
                    "Bu model deneysel aşamadadır. "
                    "Hastalığa özel bakım önerisi sunulmamaktadır."
                )

            elif sonuc.get("uyari"):
                st.warning(
                    "Model sonucunda uyarı bulunduğu için "
                    "bakım önerisi gösterilmiyor."
                )

            else:
                satir = bilgi_satiri(
                    pid, sonuc["tahmin_sinif_adi"]
                )

                if satir is None:
                    st.info("Bu sınıf için bakım önerisi bulunamadı.")

                else:
                    st.info(
                        "Bu bilgiler taslak bakım bilgileridir. "
                        "Uzman doğrulaması gerektirir."
                    )

                    st.markdown(
                        f"**Belirti:** {satir['belirti']}\n\n"
                        f"**Önerilen uygulama:** {satir['onerilen_uygulama']}\n\n"
                        f"**Dikkat:** {satir['dikkat_notu']}\n\n"
                        f"*Kaynak: {satir['kaynak']}*"
                    )

    st.markdown('<div class="altbilgi">Bu bir araştırma prototipidir. Sonuçlar bir ziraat uzmanının yerini tutmaz.</div>',
                unsafe_allow_html=True)


main()
