"""Plaka tespiti: `open-image-models` (ONNX YOLOv9) backend'i.

Eski YOLOv8 ağırlığı (`Koushim/yolov8-license-plate-detection`) Türk
plakalarını zaman zaman kaçırıyordu. Onun yerine plaka algılamaya özel
eğitilmiş YOLOv9 ağırlıkları kullanıyoruz (end-to-end, ONNX, CoreML/CPU).
Ağırlıklar ilk çalıştırmada `~/.cache/open-image-models/` altına
otomatik indirilir (~27 MB).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


DEFAULT_MODEL = "yolo-v9-s-608-license-plate-end2end"


@dataclass
class Detection:
    """Tek bir plaka tespitinin sonucu."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def kirp(self, gorsel: np.ndarray, kenar_boslugu: int = 2) -> np.ndarray:
        """Verilen görselden plaka bölgesini kırpar (küçük kenar boşluğu ile)."""
        h, w = gorsel.shape[:2]
        x1 = max(0, self.x1 - kenar_boslugu)
        y1 = max(0, self.y1 - kenar_boslugu)
        x2 = min(w, self.x2 + kenar_boslugu)
        y2 = min(h, self.y2 + kenar_boslugu)
        return gorsel[y1:y2, x1:x2].copy()


class PlakaDetector:
    """`open-image-models` YOLOv9 plaka dedektörü sarmalayıcısı.

    En-boy oranı filtresi: Gerçek TR plakaları tek sıra ~4.7:1, çift
    sıra ~2:1 civarındadır. Bu aralığın dışında kalan kutular (kare
    logo, dikey sticker) elenir. Böylece yanlış pozitif azalır.
    """

    def __init__(
        self,
        model_adi: Optional[str] = None,
        conf_esigi: float = 0.25,
        min_en_boy: float = 1.5,
        max_en_boy: float = 7.0,
        min_alan_piksel: int = 400,
    ) -> None:
        from open_image_models import LicensePlateDetector  # lazy import

        self.model_adi = model_adi or DEFAULT_MODEL
        self.model = LicensePlateDetector(
            detection_model=self.model_adi,
            conf_thresh=conf_esigi,
        )
        self.conf_esigi = conf_esigi
        self.min_en_boy = min_en_boy
        self.max_en_boy = max_en_boy
        self.min_alan_piksel = min_alan_piksel

    def tespit_et(self, gorsel: np.ndarray) -> List[Detection]:
        """BGR NumPy görselinden plaka tespitlerini çıkarır.

        `open-image-models` BGR bekler ve kare köşelerini tam sayı olarak
        döndürür.
        """
        ham = self.model.predict(gorsel)
        # API, tek görsel verildiğinde `list[DetectionResult]` döner;
        # batch verildiğinde `list[list[...]]`. Biz tek görsel veriyoruz.
        if ham and isinstance(ham[0], list):
            ham = ham[0]

        tespitler: List[Detection] = []
        for d in ham:
            bb = d.bounding_box
            w = int(bb.x2) - int(bb.x1)
            h = int(bb.y2) - int(bb.y1)
            if w <= 0 or h <= 0:
                continue
            en_boy = w / float(h)
            alan = w * h
            if en_boy < self.min_en_boy or en_boy > self.max_en_boy:
                continue
            if alan < self.min_alan_piksel:
                continue
            tespitler.append(
                Detection(
                    x1=int(bb.x1),
                    y1=int(bb.y1),
                    x2=int(bb.x2),
                    y2=int(bb.y2),
                    confidence=float(d.confidence),
                )
            )

        tespitler.sort(key=lambda d: d.confidence, reverse=True)
        return tespitler
