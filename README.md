# Plaka Tanıma — Kullanım Kılavuzu

Bu proje, bir görseldeki **araç plakasını tespit edip okuyan** bir bilgisayar
görmesi ödevidir. İki arayüz sunar:

- **Streamlit web arayüzü** (`app.py`) — görsel yükle, sonuçları tarayıcıda gör
- **CLI script** (`infer.py`) — komut satırından tek bir görsel işle

Yığın:
- **Tespit**: [`open-image-models`](https://github.com/ankandrew/open-image-models) içerisindeki plakaya özel eğitilmiş **ONNX YOLOv9** (`yolo-v9-s-608-license-plate-end2end`)
- **OCR**: [`fast-plate-ocr`](https://github.com/ankandrew/fast-plate-ocr) içerisindeki **Compact Convolutional Transformer** modeli (`cct-s-v2-global-model`)
- **Klasik CV**: OpenCV ile gri tonlama + CLAHE + bilateralFilter + adaptif eşikleme (dersteki temel adımları göstermek ve OCR doğruluğunu artırmak için)

## 1. Kurulum

### 1.1. Python sürümü

Python **3.10+** gereklidir (`fast-plate-ocr` gereksinimi). Geliştirme
Python **3.11** üzerinde yapıldı. macOS için:

```bash
brew install python@3.11
```

### 1.2. Sanal ortam ve bağımlılıklar

```bash
cd plaka-tanima

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

Toplam indirme boyutu ~250 MB (onnxruntime + OpenCV + Streamlit + bağımlılıklar).
Eski `torch + ultralytics + easyocr` yığınına göre **dramatik biçimde daha küçük**.

### 1.3. İlk çalıştırmada yapılan otomatik indirmeler

Uygulamayı ilk kez çalıştırdığında:

- **Plaka tespit modeli**: `yolo-v9-s-608-license-plates-end2end.onnx` (~27 MB)
  → `~/.cache/open-image-models/` altına
- **Plaka OCR modeli**: `cct_s_v2_global.onnx` (~5 MB)
  → `~/.cache/fast-plate-ocr/` altına

Sonraki açılışlarda tekrar indirilmez.

## 2. Kullanım

### 2.1. Streamlit web arayüzü

```bash
source .venv/bin/activate
streamlit run app.py
```

Tarayıcıda otomatik açılan sayfadan (varsayılan `http://localhost:8501`)
bir araç görseli yükle. Uygulama:

1. YOLOv9 ile görseldeki plakayı/plakaları tespit eder
2. Kırpılmış plaka üzerinde CCT OCR modeliyle karakterleri okur
3. Türk plaka kalıbına göre doğrular (`34 ABC 123` gibi biçimlendirir)
4. Her plaka için bölge (ülke) tahminini de gösterir (bonus)

Sol kenar çubuğunda **"Tespit güven eşiği"** kaydırıcısıyla hassasiyeti
ayarlayabilir, **"Ön işleme adımlarını göster"** onay kutusuyla
klasik CV ara çıktılarını açıp kapatabilirsin.

### 2.2. CLI (komut satırı)

```bash
source .venv/bin/activate

python infer.py --image samples/arac1.jpg

python infer.py --image kendi_foto.jpg --output sonuc.jpg

python infer.py --image zor_foto.jpg --conf 0.15
```

Parametreler:

| Parametre | Kısa | Açıklama |
|---|---|---|
| `--image` | `-i` | **Zorunlu.** İşlenecek görsel. |
| `--output` | `-o` | Sonuç görselinin yazılacağı yol. Verilmezse `<isim>_sonuc.jpg`. |
| `--conf` | — | Tespit güven eşiği (varsayılan `0.25`). |

CLI ayrıca her tespit için terminale şunları yazar:

```
#1  plaka='34 ABC 123'    ham='34ABC123'    TR=GEÇERLİ  det_conf=0.83 ocr_conf=1.00 bolge=Turkey(0.99)
```

### 2.3. Örnek görseller

`samples/` klasöründe, ağ bağlantısı olmadan da denenebilsin diye
**sentetik** olarak üretilmiş 3 örnek görsel vardır. Kendi araç
fotoğraflarınla test etmek için sadece dosya yolunu değiştir; gerçek
fotoğraflarda model **çok daha iyi** sonuç verir çünkü gerçek plaka
görselleri üzerinde eğitilmiştir.

## 3. Proje yapısı

```
plaka-tanima/
├── app.py                  # Streamlit arayüzü
├── infer.py                # CLI: tek görsel üzerinde çalıştırma
├── plaka/
│   ├── __init__.py
│   ├── detector.py         # open-image-models YOLOv9 sarmalayıcı
│   ├── ocr.py              # fast-plate-ocr CCT OCR + TR doğrulama
│   └── utils.py            # Görselleştirme yardımcıları
├── samples/
│   ├── generate_samples.py # Sentetik örnek üretici
│   └── arac*.jpg           # Örnek görseller
├── requirements.txt
├── README.md               # Bu dosya
└── TANITIM.md              # Proje tanıtım / rapor
```

## 4. Sorun giderme

**`ModuleNotFoundError`**
Sanal ortamı aktifleştirmeyi unutmuş olabilirsin:
`source .venv/bin/activate`

**`fast-plate-ocr` kurulmuyor: `Requires Python >=3.10`**
`python --version` çıktısı 3.10+ olmalı. Python 3.9'da çalışmaz.
`brew install python@3.11` ile yeni Python kurup venv'i yeniden oluştur.

**Model indirmesi başarısız**
Kurumsal ağ / proxy arkasındaysan Hugging Face Hub'a ulaşamıyor
olabilirsin. İlk kurulumu normal ağda yap, modeller cache'lenir.

**Plaka tespit edilmiyor**
Güven eşiğini düşürmeyi dene: CLI'da `--conf 0.1`, Streamlit'te sol
paneldeki kaydırıcı. En-boy oranı filtresi (1.5–7.0) küçük logoların
plaka olarak algılanmasını zaten engeller.

**OCR yanlış okuyor**
CCT modeli Türk plakalarında genelde çok yüksek doğrulukla çalışır,
ancak aşırı eğik, bulanık veya çok düşük çözünürlüklü plakalar
zorlayıcı olabilir. Mümkünse plakanın daha net/karşıdan göründüğü bir
kareyi dene.

## 5. Lisans / kaynaklar

- [`fast-plate-ocr`](https://github.com/ankandrew/fast-plate-ocr) — Apache-2.0
- [`open-image-models`](https://github.com/ankandrew/open-image-models) — MIT
- [`onnxruntime`](https://onnxruntime.ai) — MIT
- [OpenCV](https://opencv.org) — Apache-2.0
- [Streamlit](https://streamlit.io) — Apache-2.0
