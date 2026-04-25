"""CLI: tek bir görselde plaka tespiti + OCR.

Kullanım:
    python infer.py --image samples/arac1.jpg
    python infer.py --image samples/arac1.jpg --output sonuc.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from plaka import PlakaDetector, PlakaOCR, gorsel_yukle, kutulari_ciz


def main() -> int:
    ayristirici = argparse.ArgumentParser(
        description="YOLOv8 + EasyOCR ile plaka tanıma (CLI)."
    )
    ayristirici.add_argument(
        "--image",
        "-i",
        required=True,
        type=Path,
        help="İşlenecek görsel dosyasının yolu.",
    )
    ayristirici.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Çıktı görselinin kaydedileceği yol (verilmezse yazdırılır).",
    )
    ayristirici.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO güven eşiği (varsayılan 0.25).",
    )
    argumanlar = ayristirici.parse_args()

    if not argumanlar.image.exists():
        print(f"[HATA] Görsel bulunamadı: {argumanlar.image}", file=sys.stderr)
        return 2

    print(f"[+] Görsel yükleniyor: {argumanlar.image}")
    gorsel = gorsel_yukle(argumanlar.image)

    print("[+] Modeller hazırlanıyor (ilk çalıştırmada indirme yapılabilir)...")
    detector = PlakaDetector(conf_esigi=argumanlar.conf)
    ocr = PlakaOCR()

    print("[+] Plaka tespiti yapılıyor...")
    tespitler = detector.tespit_et(gorsel)
    if not tespitler:
        print("[!] Plaka bulunamadı.")
        return 1

    print(f"[+] {len(tespitler)} plaka bölgesi bulundu. OCR çalıştırılıyor...")
    ocr_sonuclari = []
    for i, tespit in enumerate(tespitler, start=1):
        kirpinti = tespit.kirp(gorsel)
        sonuc = ocr.oku(kirpinti)
        ocr_sonuclari.append(sonuc)
        gecerli = "GEÇERLİ" if sonuc.gecerli_tr else "ŞÜPHELİ"
        bolge_str = ""
        if sonuc.bolge:
            bolge_str = f" bolge={sonuc.bolge}({sonuc.bolge_guveni:.2f})"
        print(
            f"    #{i}  plaka={sonuc.plaka!r:20s} ham={sonuc.ham_metin!r:15s} "
            f"TR={gecerli}  det_conf={tespit.confidence:.2f} ocr_conf={sonuc.guven:.2f}"
            f"{bolge_str}"
        )

    ciktili_gorsel = kutulari_ciz(gorsel, tespitler, ocr_sonuclari)

    if argumanlar.output is not None:
        argumanlar.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(argumanlar.output), ciktili_gorsel)
        print(f"[+] Sonuç yazıldı: {argumanlar.output}")
    else:
        varsayilan = argumanlar.image.with_name(
            argumanlar.image.stem + "_sonuc" + argumanlar.image.suffix
        )
        cv2.imwrite(str(varsayilan), ciktili_gorsel)
        print(f"[+] Sonuç yazıldı: {varsayilan}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
