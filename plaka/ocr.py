"""Plaka kırpıntısı üzerinde OCR ve Türk plaka doğrulaması.

`fast-plate-ocr` üzerindeki **Compact Convolutional Transformer** tabanlı,
global plaka veri setinde eğitilmiş `cct-s-v2-global-model` kullanıyoruz.
Bu model sadece 5 MB, ONNX ile çalışır, CPU'da bile milisaniyelerde cevap
verir ve Türk plakalarında çok yüksek doğruluk sağlar. Ek bonus: her
tahmin için **bölge (ülke) tahmini** de döndürür.

Ek olarak dersteki klasik CV adımlarını göstermek amacıyla **görsel
hazırlama** (gri tonlama, CLAHE, bilateralFilter, adaptif eşikleme) adımları
da korundu — model doğrudan kırpıntıyı kabul ettiği için bu adımlar
hazırlayıcı/açıklayıcı olarak `on_isleme` ve `adaptif_esikleme`
yardımcılarında bulunur ve Streamlit panelinde görselleştirilir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np


TR_PLAKA_REGEX = re.compile(r"^(\d{2})\s?([A-Z]{1,3})\s?(\d{2,4})$")

# fast-plate-ocr'ın bazen karıştırdığı (nadiren) karakterler için
# konum-temelli düzeltme yine koruyoruz.
HARFE_DONUSTUR = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

RAKAMA_DONUSTUR = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}


@dataclass
class OCRSonuc:
    """Bir plaka kırpıntısı üzerinden çıkarılan OCR sonucu."""

    ham_metin: str
    temiz_metin: str
    plaka: Optional[str]
    gecerli_tr: bool
    guven: float
    bolge: Optional[str] = None
    bolge_guveni: float = 0.0
    parcalar: List[tuple] = field(default_factory=list)


def on_isleme(kirpinti: np.ndarray) -> np.ndarray:
    """OCR öncesi klasik CV ön işleme zinciri (görselleştirme amaçlı).

    Modern OCR modeli ham görseli kabul ettiği için bu adım
    zorunluluk değildir, ama dersteki klasik CV adımlarını
    (gri + CLAHE + bilateralFilter) uygulayıp Streamlit panelinde
    göstermek için kullanışlıdır. Aynı zamanda düşük kontrastlı /
    çok küçük plakalarda modelin ham kırpıntısıyla karşılaştırmak
    üzere yedek bir OCR denemesi yapmamıza izin verir.
    """
    if kirpinti.ndim == 3:
        gri = cv2.cvtColor(kirpinti, cv2.COLOR_BGR2GRAY)
    else:
        gri = kirpinti.copy()

    h = gri.shape[0]
    if h < 64:
        olcek = 64.0 / max(1, h)
        gri = cv2.resize(
            gri,
            None,
            fx=olcek,
            fy=olcek,
            interpolation=cv2.INTER_CUBIC,
        )

    gri = cv2.bilateralFilter(gri, d=5, sigmaColor=25, sigmaSpace=25)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gri = clahe.apply(gri)
    return gri


def adaptif_esikleme(gri: np.ndarray) -> np.ndarray:
    """OCR için ikinci bir varyant; bazı görsellerde daha iyi okunabilir."""
    return cv2.adaptiveThreshold(
        gri,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10,
    )


def _tr_eki_temizle(metin: str) -> str:
    """Türk plakasının solundaki mavi şeritteki 'TR' ülke kodu bazen OCR'a
    karışır. Metnin baş/son kısmında yer alan ``TR`` tokenlerini temizler.
    """
    if len(metin) >= 6 and metin.startswith("TR"):
        metin = metin[2:]
    if len(metin) >= 6 and metin.endswith("TR"):
        metin = metin[:-2]
    return metin


def _split_dene(metin: str, m: int, d: int) -> Optional[str]:
    """Belirli bir (M harf, D rakam) split'ini dener.

    İlk 2 karakteri rakama, ortadaki M karakteri harfe, son D karakteri
    rakama zorlamaya çalışır. Bir karakter hedef tipe dönüştürülemiyorsa
    ``None`` döner.
    """
    n = 2 + m + d
    if len(metin) != n:
        return None
    karakterler = list(metin)

    for i in range(2):
        if not karakterler[i].isdigit():
            if karakterler[i] in RAKAMA_DONUSTUR:
                karakterler[i] = RAKAMA_DONUSTUR[karakterler[i]]
            else:
                return None

    for i in range(2, 2 + m):
        if not karakterler[i].isalpha():
            if karakterler[i] in HARFE_DONUSTUR:
                karakterler[i] = HARFE_DONUSTUR[karakterler[i]]
            else:
                return None

    for i in range(2 + m, n):
        if not karakterler[i].isdigit():
            if karakterler[i] in RAKAMA_DONUSTUR:
                karakterler[i] = RAKAMA_DONUSTUR[karakterler[i]]
            else:
                return None

    return "".join(karakterler)


def _pozisyona_gore_duzelt(metin: str) -> str:
    """TR plaka kalıbına uydurmak için konuma göre karakter düzeltmesi.

    Kalıp: [RAKAM RAKAM] [HARF 1-3] [RAKAM 2-4]

    Strateji:
    1. Ham metin zaten regex'e uyuyorsa aynen döndür.
    2. Aksi halde, **3 harfli → 2 harfli → 1 harfli** orta tercih
       sırasıyla tüm geçerli (M, D) splitlerini dene; ilk uyanı seç.

    3 harfli ortayı öncelikli yapmamızın nedeni: modern Türk plakalarında
    baskın kalıp 3 harftir (ör. 34 BAB 544). CCT OCR modeli B↔8, O↔0, I↔1
    karışıklığını ara sıra yapar; greedy "mümkün olduğunca çok rakam al"
    stratejisi bu durumda 3 harfi 2'ye indirip yanlış yorum veriyordu.
    """
    if TR_PLAKA_REGEX.match(metin):
        return metin

    n = len(metin)
    if n < 5 or n > 9:
        return metin

    for m in (3, 2, 1):
        d = n - 2 - m
        if d < 2 or d > 4:
            continue
        aday = _split_dene(metin, m, d)
        if aday is not None and TR_PLAKA_REGEX.match(aday):
            return aday

    return metin


def _yalnizca_plakalik(metin: str) -> str:
    """Harf + rakamlar dışındaki tüm karakterleri atar, büyük harfe çevirir."""
    import string

    izinli = set(string.ascii_uppercase + string.digits)
    return "".join(ch for ch in metin.upper() if ch in izinli)


class PlakaOCR:
    """`fast-plate-ocr` tabanlı plaka okuyucu.

    Model (`cct-s-v2-global-model`) ilk çağrıda indirilir ve
    `~/.cache/fast-plate-ocr/` altına yerleşir. CPU'da çalışır, GPU
    gerektirmez.
    """

    def __init__(
        self,
        model_adi: str = "cct-s-v2-global-model",
        device: str = "cpu",
    ) -> None:
        from fast_plate_ocr import LicensePlateRecognizer  # lazy

        self.model_adi = model_adi
        self.recognizer = LicensePlateRecognizer(
            hub_ocr_model=model_adi,
            device=device,
        )

    def _ocr(self, kirpinti_bgr: np.ndarray) -> Optional[dict]:
        """Tek bir BGR kırpıntıdan {plate, conf, region, region_prob} döndürür."""
        if kirpinti_bgr is None or kirpinti_bgr.size == 0:
            return None
        if kirpinti_bgr.ndim == 2:
            rgb = cv2.cvtColor(kirpinti_bgr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(kirpinti_bgr, cv2.COLOR_BGR2RGB)
        preds = self.recognizer.run(rgb, return_confidence=True)
        if not preds:
            return None
        p = preds[0]
        ortalama_conf = float(np.mean(p.char_probs)) if p.char_probs is not None else 0.0
        return {
            "plate": _yalnizca_plakalik(p.plate or ""),
            "conf": ortalama_conf,
            "region": getattr(p, "region", None),
            "region_prob": float(getattr(p, "region_prob", 0.0) or 0.0),
        }

    def oku(self, kirpinti: np.ndarray) -> OCRSonuc:
        """Tek bir plaka kırpıntısından plaka metnini çıkarır.

        Model iki farklı girdi üzerinde çalıştırılır (ham kırpıntı ve
        klasik CV ön-işlemeli gri görsel); TR regex'ine uyan, yoksa en
        yüksek güvenli olan seçilir.
        """
        varyantlar: List[tuple[str, np.ndarray]] = [("ham", kirpinti)]

        if kirpinti is not None and kirpinti.size > 0:
            try:
                gri = on_isleme(kirpinti)
                varyantlar.append(("gri_clahe", cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)))
            except cv2.error:
                pass

        adaylar: List[tuple] = []
        for etiket, img in varyantlar:
            sonuc = self._ocr(img)
            if sonuc is None or not sonuc["plate"]:
                continue
            ham = sonuc["plate"]
            temiz = _pozisyona_gore_duzelt(_tr_eki_temizle(ham))
            eslesme = TR_PLAKA_REGEX.match(temiz)
            if eslesme:
                il, harf, numara = eslesme.groups()
                plaka_metni: Optional[str] = f"{il} {harf} {numara}"
                gecerli = True
            else:
                plaka_metni = temiz if temiz else None
                gecerli = False

            skor = (
                (100.0 if gecerli else 0.0)
                + min(len(temiz), 10) * 2.0
                + sonuc["conf"] * 5.0
            )
            adaylar.append((skor, etiket, ham, temiz, gecerli, plaka_metni, sonuc))

        if not adaylar:
            return OCRSonuc(
                ham_metin="",
                temiz_metin="",
                plaka=None,
                gecerli_tr=False,
                guven=0.0,
            )

        adaylar.sort(key=lambda a: a[0], reverse=True)
        _skor, etiket, ham, temiz, gecerli, plaka_metni, sonuc = adaylar[0]

        return OCRSonuc(
            ham_metin=ham,
            temiz_metin=temiz,
            plaka=plaka_metni,
            gecerli_tr=gecerli,
            guven=sonuc["conf"],
            bolge=sonuc.get("region"),
            bolge_guveni=sonuc.get("region_prob", 0.0),
            parcalar=[(f"{etiket}:{ham}", sonuc["conf"])],
        )
