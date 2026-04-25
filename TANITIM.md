# Plaka Tanıma Projesi — Tanıtım / Rapor

**Ders:** Bilgisayar Görmesi
**Konu:** Araç plakası tespiti ve tanıma (License Plate Recognition — LPR)

---

## 1. Problem tanımı

Bir araç fotoğrafı verildiğinde:

1. Görseldeki plaka bölgesinin **yerini bul** (object detection)
2. Plakanın **metnini oku** (optical character recognition — OCR)
3. Okunan metnin bir **Türk plakası** olup olmadığını doğrula

Son kullanıcıya hem **web arayüzü** (Streamlit) hem de **CLI** olarak
sunulan, tek bir görselden plakayı bulup okuyabilen bitmiş bir pipeline
hedeflendi.

## 2. Genel pipeline

```
   Görsel  ──▶  YOLOv9 plaka tespiti (ONNX)  ──▶  En-boy oranı filtresi
                                                          │
                                                          ▼
                                                 Plaka kırpma
                                                          │
                              ┌───────────────────────────┼──────────────────────────┐
                              ▼                                                      ▼
                 Ham kırpıntı → CCT OCR                            Gri + CLAHE + bilateralFilter → CCT OCR
                              │                                                      │
                              └───────────────────┐            ┌─────────────────────┘
                                                  ▼            ▼
                                            En yüksek skorlu sonucu seç
                                                        │
                                                        ▼
                                  TR regex doğrulama + konuma göre düzeltme
                                                        │
                                                        ▼
                               Sonuç: kutular + okunan plaka + bölge tahmini
```

Aynı akışın Mermaid versiyonu:

```mermaid
flowchart LR
    img[Gorsel] --> det["YOLOv9 ONNX<br/>plaka tespiti"]
    det --> filtre["En-boy orani<br/>ve alan filtresi"]
    filtre --> crop[Plaka kirpma]
    crop --> ham[Ham kirpinti]
    crop --> pre["Gri + CLAHE +<br/>bilateralFilter"]
    ham --> ocr1["CCT OCR<br/>(cct-s-v2-global)"]
    pre --> ocr2["CCT OCR<br/>(cct-s-v2-global)"]
    ocr1 --> sec[En yuksek skor]
    ocr2 --> sec
    sec --> post["Regex dogrulama<br/>+ karakter duzeltme"]
    post --> out["Sonuc:<br/>kutular + metin + bolge"]
```

## 3. Kullanılan yöntem ve nedenleri

### 3.1. Neden `open-image-models` (YOLOv9 ONNX)?

Proje başlangıçta Ultralytics + Hugging Face üzerindeki bir YOLOv8
plaka ağırlığıyla başladı ancak gerçek fotoğraflarda **plakayı
kaçırıp hood sticker / logo gibi yanlış bölgeleri plaka sanıyordu**.
Bunun yerine:

- **YOLOv9-S 608×608** ağırlıkları (ONNX), plaka tespiti için
  özel eğitilmiş ve açık kaynak olarak yayımlanmış modelleri kullanır.
- **End-to-end ONNX**: Torch yok, ultralytics yok — sadece `onnxruntime`.
  Kurulum boyutu dramatik biçimde küçüldü.
- **Apple Silicon / CPU'da hızlı** (CoreML execution provider otomatik
  etkinleştirilir).
- Sonuçlar gerçek TR plaka fotoğraflarında belirgin şekilde daha doğru.

Ek olarak **en-boy oranı filtresi** (`1.5 ≤ w/h ≤ 7.0`) ve
**minimum alan filtresi** (`≥ 400 px`) ile sticker / logo gibi
yanlış pozitifler elenir.

### 3.2. Neden `fast-plate-ocr` (CCT)?

Proje başlangıçta `EasyOCR` (İngilizce modeli) kullanıldı fakat
EasyOCR **genel amaçlı** bir metin okuma modelidir; plaka yazı tipi
ve düzenine özel eğitilmemiştir. Gerçek fotoğraflarda `20 AFB 280`
yerine `F2071288` gibi tamamen yanlış sonuçlar döndürebiliyordu.

Yerine geçen model (`cct-s-v2-global-model`):

- **Plakalara özel** eğitilmiş (global plate dataset).
- **Compact Convolutional Transformer** mimarisi — evrişimli ve
  transformer tabanlı; karakterleri daha iyi ayırıyor.
- Yalnızca **~5 MB** ONNX ağırlığı.
- Çıktı olarak metin + **karakter bazlı güven skoru** + **bölge (ülke)
  tahmini** döndürür (bonus: arayüzde "bölge: Turkey %99" şeklinde
  gösterebiliriz).
- Sentetik örneklerde karakter güvenleri %99+ seviyesinde.

### 3.3. Neden klasik OpenCV ön işleme de korundu?

**Bilgisayar görmesi dersi** kapsamında klasik CV adımlarının
gösterilmesi istendi. CCT modeli ham görseli kabul etse de:

| Adım | Ne yapıyor? | Neden gösteriliyor? |
|---|---|---|
| Büyütme (`cv2.resize`) | Küçük plakaları en az 64 px yüksekliğine çıkarır | Süper örnekleme — küçük plakalarda OCR'a yardımcı |
| Gri tonlama | Renk kanallarını atar | Ders konusunun temel adımı |
| `bilateralFilter` | Kenarları koruyarak yumuşatır | Kenar-koruyan filtrelemenin klasik örneği |
| CLAHE | Yerel histogram eşitleme | Yerel kontrast artırma |
| Adaptif eşikleme | Yerel eşik ile siyah-beyaz | Eşikleme ve binarizasyon |

Bu adımların çıktıları Streamlit panelinde görünür (plaka kırpıntısının
altında "Gri + CLAHE" ve "Adaptif eşikleme" küçük resimleri olarak).
Ayrıca CCT OCR modeli bu ön işlenmiş görsele de ayrıca koşturulur ve
ham kırpıntı ile **yarışır**; hangi varyant daha iyi sonuç verirse o
seçilir.

### 3.4. Post-processing ve Türk plakası doğrulama

Model çıktısı saf metindir. Türk plaka formatı kesin bir yapıya sahip:

```
[2 RAKAM]  [1–3 HARF]  [2–4 RAKAM]
  Örnek:   34 ABC 123    ·    06 K 4567    ·    35 XY 89
```

Regex:

```
^\d{2}\s?[A-Z]{1,3}\s?\d{2,4}$
```

Ayrıca yaygın OCR karışıklıkları (O↔0, I↔1, B↔8, S↔5, G↔6, Z↔2, D↔0,
Q↔0, L↔1) **karakterin plaka içindeki pozisyonuna göre** düzeltilir:

- İlk iki karakter **rakam olmalı** → "O4 ABC 123" → "04 ABC 123"
- Ortadaki karakterler **harf olmalı**
- Sondaki karakterler **rakam olmalı** → "34 ABC I23" → "34 ABC 123"

Plakanın sol mavi şeridindeki "TR" ülke kodu OCR'a karışırsa
(`TR34ABC123`), baş/son "TR" tokenleri de temizlenir.

## 4. Modüller ve sorumlulukları

| Dosya | Rol |
|---|---|
| `plaka/detector.py` | `PlakaDetector` sınıfı; `open-image-models` YOLOv9 ile tespit + en-boy/alan filtresi. |
| `plaka/ocr.py` | `PlakaOCR` sınıfı; `fast-plate-ocr` CCT modeli, klasik CV ön-işleme, regex doğrulama ve karakter düzeltmesi. |
| `plaka/utils.py` | Görsel yükleme ve tespit kutularının üzerine plaka metni çizen yardımcılar. |
| `infer.py` | CLI giriş noktası. |
| `app.py` | Streamlit arayüzü; ön işleme ara görselleri, bölge tahmini, güven skorları. |
| `samples/generate_samples.py` | İnternetsiz smoke-test için sentetik araç+plaka görselleri üretir. |

## 5. Geliştirme süreci ve öğrenilenler

Proje boyunca birden fazla iterasyon yapıldı:

1. **v1**: YOLOv8 (Ultralytics / HF Koushim ağırlığı) + EasyOCR.
   Sentetik örneklerde iyi çalıştı ama gerçek fotoğraflarda
   plakayı zaman zaman kaçırıp sticker/logo seçiyordu; OCR da
   `20 AFB 280` yerine `F2071288` okuyordu.

2. **v2**: Aynı yığına **en-boy oranı filtresi**, **iki varyantlı
   OCR** (gri + adaptif eşikleme) ve **satır-temelli metin
   birleştirme** eklendi. Sentetik örnekler hâlâ doğru, gerçek
   fotoğraflarda iyileşme oldu ama yeterli değildi.

3. **v3 (mevcut)**: Plaka algılamaya özel eğitilmiş YOLOv9 ONNX +
   plaka tanımaya özel Compact Convolutional Transformer OCR.
   Sonuç: dramatik doğruluk artışı, proje boyutu ciddi küçüldü
   (torch + ultralytics + easyocr kaldırıldı).

Bu süreç, **doğru yaklaşımı seçmenin klasik CV tekniklerinden veya
genel amaçlı DL modellerinden daha kritik olduğunu** ve **alana özel
ince ayarlı modelleri tercih etmenin** hem doğruluğu hem kurulum
maliyetini nasıl iyileştirdiğini iyi bir şekilde gösteriyor.

## 6. Sınırlılıklar

- **Model kendi verimizle fine-tune edilmedi.** Hazır "global"
  ağırlıklar kullanıldı; yine de TR plakalarında %99+ karakter güveni
  elde ediliyor.
- **Aşırı eğik/örtülü plakalar**: Çok eğik perspektif veya büyük oranda
  örtülü plakalar zorlayıcı olabilir.
- **Tek kare / görsel.** Video, canlı kamera akışı veya toplu işleme
  kapsam dışında (kod yapısı sonradan eklemeye uygun).

## 7. Olası geliştirmeler

- **Video / webcam akışı** desteği (OpenCV `VideoCapture` + Streamlit `st.camera_input`).
- **Plaka takibi** (IoU-based veya DeepSORT) ile bir plakanın birden
  fazla karede okunup **oy çoğunluğu** ile son metne karar vermek.
- **Perspektif düzeltme**: Eğik plakaları `cv2.getPerspectiveTransform`
  ile dikleştirerek OCR doğruluğunu artırmak.
- **İl plakası doğrulama**: 01–81 arası geçerli il kodlarını kontrol etmek.
- **Türk plakasına özel fine-tuning**: Kendi topladığımız veri setiyle
  CCT modelini ince ayarlamak.

## 8. Sonuç

Plakaya özel eğitilmiş ONNX YOLOv9 + Compact Convolutional Transformer OCR
zinciri, **bilgisayar görmesi dersi** kapsamında:

- **Dersteki temel konuları** (gri tonlama, CLAHE, filtreleme, eşikleme)
  görselleştirerek koruyor,
- **Modern, alana özel derin öğrenme** modelleriyle pratikte yüksek
  doğrulukta çalışan bir son ürün ortaya koyuyor,
- Hem **CLI** hem **web arayüzü** sunarak sunum/demo için uygun,
- Torch gerektirmeden, yalnızca `onnxruntime` üzerinden CPU'da hızlı
  çalışıyor,
- Projenin önceki sürümlerine kıyasla hem **çok daha küçük** hem
  **çok daha doğru**.

Kullanım detayları için [`README.md`](README.md) dosyasına bakınız.
