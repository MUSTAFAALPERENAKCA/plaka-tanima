"""Streamlit arayüzü: plaka tanıma demosu.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import io
from typing import List

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from plaka import PlakaDetector, PlakaOCR, kutulari_ciz
from plaka.ocr import adaptif_esikleme, on_isleme


st.set_page_config(
    page_title="Plaka Tanıma",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource(show_spinner="Modeller yükleniyor (ilk açılışta biraz uzun sürebilir)...")
def _modelleri_yukle(conf_esigi: float):
    detector = PlakaDetector(conf_esigi=conf_esigi)
    ocr = PlakaOCR()
    return detector, ocr


def _pil_den_bgr(pil_gorsel: Image.Image) -> np.ndarray:
    rgb = np.array(pil_gorsel.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_den_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.title("🚗 Plaka Tanıma Demosu")
    st.caption(
        "ONNX YOLOv9 ile plaka tespiti, ardından plakalara özel eğitilmiş "
        "Compact Convolutional Transformer (CCT) OCR modeli ile karakter okuma. "
        "Türk plaka formatı regex ile doğrulanır."
    )

    with st.sidebar:
        st.header("Ayarlar")
        conf_esigi = st.slider(
            "Tespit güven eşiği",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Bu değerin altındaki tespitler elenir.",
        )
        goster_detaylar = st.checkbox("Ön işleme adımlarını göster", value=True)
        st.markdown("---")
        st.markdown(
            "**Modeller**\n\n"
            "- Tespit: `yolo-v9-s-608-license-plate-end2end`\n"
            "- OCR: `cct-s-v2-global-model`"
        )

    yuklenen = st.file_uploader(
        "Bir araç görseli yükle",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if yuklenen is None:
        st.info("Başlamak için yukarıdan bir görsel yükle.")
        st.markdown(
            "**İpucu**: `samples/` klasöründeki örnek görsellerden birini kullanabilirsin."
        )
        return

    pil_gorsel = Image.open(io.BytesIO(yuklenen.read()))
    gorsel_bgr = _pil_den_bgr(pil_gorsel)

    detector, ocr = _modelleri_yukle(conf_esigi)
    detector.conf_esigi = conf_esigi  # slider değiştiğinde uygulansın
    detector.model.conf_thresh = conf_esigi

    with st.spinner("Plakalar tespit ediliyor ve okunuyor..."):
        tespitler = detector.tespit_et(gorsel_bgr)
        ocr_sonuclari: List = []
        for tespit in tespitler:
            kirpinti = tespit.kirp(gorsel_bgr)
            ocr_sonuclari.append(ocr.oku(kirpinti))

    sol, sag = st.columns([3, 2])

    with sol:
        st.subheader("Sonuç görseli")
        if tespitler:
            ciktili = kutulari_ciz(gorsel_bgr, tespitler, ocr_sonuclari)
            st.image(_bgr_den_rgb(ciktili), use_container_width=True)
        else:
            st.image(_bgr_den_rgb(gorsel_bgr), use_container_width=True)
            st.warning("Plaka tespit edilemedi. Güven eşiğini düşürmeyi deneyin.")

    with sag:
        st.subheader("Okunan plakalar")
        if not tespitler:
            st.write("—")
        else:
            for i, (tespit, sonuc) in enumerate(zip(tespitler, ocr_sonuclari), start=1):
                with st.container(border=True):
                    basl_col1, basl_col2 = st.columns([2, 1])
                    with basl_col1:
                        st.markdown(f"**Plaka #{i}**")
                    with basl_col2:
                        rozet = "✅ TR" if sonuc.gecerli_tr else "⚠️ Şüpheli"
                        st.markdown(rozet)

                    plaka_metni = sonuc.plaka or "—"
                    st.markdown(f"### `{plaka_metni}`")
                    bolge_satiri = ""
                    if sonuc.bolge:
                        bolge_satiri = (
                            f" · bölge: **{sonuc.bolge}** "
                            f"({sonuc.bolge_guveni * 100:.0f}%)"
                        )
                    st.caption(
                        f"ham OCR: `{sonuc.ham_metin or '—'}` · "
                        f"tespit güveni: {tespit.confidence * 100:.0f}% · "
                        f"OCR güveni: {sonuc.guven * 100:.0f}%"
                        + bolge_satiri
                    )

                    kirpinti = tespit.kirp(gorsel_bgr)
                    st.image(
                        _bgr_den_rgb(kirpinti),
                        caption="Kırpılmış plaka",
                        use_container_width=True,
                    )

                    if goster_detaylar:
                        try:
                            gri = on_isleme(kirpinti)
                            esikli = adaptif_esikleme(gri)
                            d1, d2 = st.columns(2)
                            with d1:
                                st.image(
                                    gri,
                                    caption="Gri + CLAHE",
                                    use_container_width=True,
                                    clamp=True,
                                )
                            with d2:
                                st.image(
                                    esikli,
                                    caption="Adaptif eşikleme",
                                    use_container_width=True,
                                    clamp=True,
                                )
                        except cv2.error:
                            pass

    st.divider()
    with st.expander("Pipeline nasıl çalışıyor?"):
        st.markdown(
            """
1. **YOLOv9 (`yolo-v9-s-608-license-plate-end2end`)** ONNX modeli ile
   görselde plaka bölgesi(leri) tespit edilir.
2. En-boy oranı (plakalar ~2:1 ile ~7:1 aralığında) ve minimum alan
   filtresi ile sticker / logo gibi yanlış pozitifler elenir.
3. Tespit edilen bölge **kırpılır**. Dersten öğrenilen klasik CV
   adımları (gri + CLAHE + bilateralFilter + adaptif eşikleme) sağ
   panelde görselleştirme amacıyla gösterilir.
4. **`cct-s-v2-global-model`** (Compact Convolutional Transformer)
   OCR modeli plakayı okur. Model hem ham kırpıntı hem de ön işlenmiş
   görsel üzerinde çalıştırılır ve en iyi sonuç seçilir.
5. Türk plakası kalıbı `^\\d{2}[A-Z]{1,3}\\d{2,4}$` regex'i ile
   doğrulanır; OCR'daki küçük karışıklıklar (O↔0, I↔1, B↔8, ...) konuma
   göre düzeltilir. Bonus: OCR modeli `region` (ülke) tahmini de verir.
            """
        )


if __name__ == "__main__":
    main()
