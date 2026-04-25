"""Görselleştirme ve dosya yardımcıları."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import cv2
import numpy as np

from .detector import Detection
from .ocr import OCRSonuc


def gorsel_yukle(yol: Union[str, Path]) -> np.ndarray:
    """Disk üzerindeki görseli BGR olarak yükler."""
    yol = str(yol)
    gorsel = cv2.imread(yol, cv2.IMREAD_COLOR)
    if gorsel is None:
        raise FileNotFoundError(f"Görsel okunamadı: {yol}")
    return gorsel


def _yazi_ciz(
    gorsel: np.ndarray,
    metin: str,
    x: int,
    y: int,
    arkaplan_rengi: tuple = (0, 200, 0),
    yazi_rengi: tuple = (255, 255, 255),
    olcek: float = 0.6,
    kalinlik: int = 1,
) -> None:
    """Plaka metnini okunaklı arka planlı şekilde görsele yazar."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), taban = cv2.getTextSize(metin, font, olcek, kalinlik)
    arkaplan_p1 = (x, max(0, y - h - taban - 4))
    arkaplan_p2 = (x + w + 6, y)
    cv2.rectangle(gorsel, arkaplan_p1, arkaplan_p2, arkaplan_rengi, thickness=-1)
    cv2.putText(
        gorsel,
        metin,
        (x + 3, y - taban - 2),
        font,
        olcek,
        yazi_rengi,
        kalinlik,
        cv2.LINE_AA,
    )


def kutulari_ciz(
    gorsel: np.ndarray,
    tespitler: Iterable[Detection],
    ocr_sonuclari: Optional[Iterable[Optional[OCRSonuc]]] = None,
    kutu_rengi: tuple = (0, 200, 0),
    kutu_kalinlik: int = 2,
) -> np.ndarray:
    """Tespit kutularını ve varsa OCR sonucunu görselin üzerine çizer.

    `ocr_sonuclari`, `tespitler` ile aynı uzunlukta olmalıdır; bir sonuç
    ``None`` verilirse sadece kutu çizilir.
    """
    cikti = gorsel.copy()
    tespit_listesi = list(tespitler)
    if ocr_sonuclari is None:
        ocr_listesi: list[Optional[OCRSonuc]] = [None] * len(tespit_listesi)
    else:
        ocr_listesi = list(ocr_sonuclari)

    for tespit, ocr in zip(tespit_listesi, ocr_listesi):
        cv2.rectangle(
            cikti,
            (tespit.x1, tespit.y1),
            (tespit.x2, tespit.y2),
            kutu_rengi,
            kutu_kalinlik,
        )

        etiketler: list[str] = []
        if ocr is not None and ocr.plaka:
            etiketler.append(ocr.plaka)
        etiketler.append(f"{tespit.confidence * 100:.0f}%")
        etiket = " | ".join(etiketler)

        y_yazi = tespit.y1 if tespit.y1 > 20 else tespit.y2 + 20
        _yazi_ciz(cikti, etiket, tespit.x1, y_yazi, arkaplan_rengi=kutu_rengi)

    return cikti
