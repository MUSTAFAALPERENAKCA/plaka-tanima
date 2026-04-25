"""Sentetik örnek görseller üretir.

İnternet bağlantısı / lisans sorunu olmadan projenin hızlıca
denenebilmesi için küçük, realistik görünümlü mock araç görselleri
oluşturur. Plaka alanına standart formatta Türk plakaları basar.

Kullanım:
    python samples/generate_samples.py
Çıktılar `samples/` klasörüne yazılır.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


BURADA = Path(__file__).parent


def _plaka_ciz(
    canvas: np.ndarray,
    metin: str,
    merkez: tuple[int, int],
    plaka_w: int = 360,
    plaka_h: int = 90,
) -> None:
    """Canvas üzerine beyaz zeminli, siyah yazılı bir TR plaka çizer."""
    cx, cy = merkez
    x1 = cx - plaka_w // 2
    y1 = cy - plaka_h // 2
    x2 = x1 + plaka_w
    y2 = y1 + plaka_h

    cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (30, 30, 30), -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 245, 245), -1)

    mavi_genislik = int(plaka_w * 0.08)
    cv2.rectangle(canvas, (x1, y1), (x1 + mavi_genislik, y2), (180, 70, 20), -1)
    cv2.putText(
        canvas,
        "TR",
        (x1 + 3, y2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    font = cv2.FONT_HERSHEY_DUPLEX
    olcek = 1.6
    kalinlik = 3
    (tw, th), _ = cv2.getTextSize(metin, font, olcek, kalinlik)
    tx = x1 + mavi_genislik + ((plaka_w - mavi_genislik) - tw) // 2
    ty = y1 + (plaka_h + th) // 2 - 4
    cv2.putText(canvas, metin, (tx, ty), font, olcek, (20, 20, 20), kalinlik, cv2.LINE_AA)


def _arac_ciz(arkaplan_rengi: tuple[int, int, int]) -> np.ndarray:
    """Basit bir araç silueti + arka plan üretir."""
    genislik, yukseklik = 900, 600
    canvas = np.full((yukseklik, genislik, 3), arkaplan_rengi, dtype=np.uint8)

    # Asfalt zemin
    cv2.rectangle(canvas, (0, 430), (genislik, yukseklik), (90, 90, 90), -1)
    for x in range(0, genislik, 80):
        cv2.line(canvas, (x, 500), (x + 40, 500), (230, 230, 230), 3)

    # Araç gövdesi
    govde_rengi = (40, 60, 180)
    cv2.rectangle(canvas, (150, 260), (760, 460), govde_rengi, -1)
    # Tavan (trapezoid)
    tavan = np.array([[240, 260], [680, 260], [620, 170], [300, 170]], dtype=np.int32)
    cv2.fillPoly(canvas, [tavan], govde_rengi)
    # Camlar
    cv2.fillPoly(
        canvas,
        [np.array([[260, 255], [450, 255], [440, 180], [310, 180]], dtype=np.int32)],
        (190, 220, 230),
    )
    cv2.fillPoly(
        canvas,
        [np.array([[470, 255], [670, 255], [615, 180], [455, 180]], dtype=np.int32)],
        (190, 220, 230),
    )
    # Tekerler
    cv2.circle(canvas, (260, 460), 50, (20, 20, 20), -1)
    cv2.circle(canvas, (650, 460), 50, (20, 20, 20), -1)
    cv2.circle(canvas, (260, 460), 22, (180, 180, 180), -1)
    cv2.circle(canvas, (650, 460), 22, (180, 180, 180), -1)
    # Farlar
    cv2.ellipse(canvas, (180, 310), (30, 15), 0, 0, 360, (255, 255, 200), -1)
    cv2.ellipse(canvas, (730, 310), (30, 15), 0, 0, 360, (255, 255, 200), -1)
    # Tampon
    cv2.rectangle(canvas, (155, 395), (755, 430), (25, 40, 130), -1)

    return canvas


def uret() -> list[Path]:
    ornekler = [
        ("arac1.jpg", "34 ABC 123", (180, 210, 255)),
        ("arac2.jpg", "06 XY 4567", (210, 230, 210)),
        ("arac3.jpg", "35 KR 89", (230, 210, 230)),
    ]
    yazilanlar: list[Path] = []
    for dosya, plaka, arkaplan in ornekler:
        gorsel = _arac_ciz(arkaplan)
        _plaka_ciz(gorsel, plaka, merkez=(455, 412), plaka_w=360, plaka_h=90)
        hedef = BURADA / dosya
        cv2.imwrite(str(hedef), gorsel)
        yazilanlar.append(hedef)
        print(f"[+] Yazıldı: {hedef}")
    return yazilanlar


if __name__ == "__main__":
    uret()
