# Endüstriyel Anomali Tespit Sistemi (Autoencoder Tabanlı Derin Öğrenme)

**Bartın Üniversitesi / Bartın MYO — Uygulamalı Quiz**  
Bu proje, bir fabrikada çalışan endüstriyel makinelerin normal çalışma davranışlarını yalnızca sayısal sensör özelliklerinden öğrenebilen ve olası arızaları yeniden oluşturma hatası (reconstruction error) üzerinden tespit edebilen **Autoencoder tabanlı derin öğrenme** sistemini içermektedir.

---

## 1. Proje Dosya Yapısı

```text
industrial-anomaly-detection/
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py      # Bölüm 2 & 3: 1.650 kayıtlı factory_dataset.csv üretici
│   ├── train_and_evaluate.py    # Bölüm 4, 5, 6, 7, 8 & 10: Ön işleme, eğitim, analiz, kayıt
│   └── system_tests.py          # Bölüm 9: 8 senaryolu sistem doğrulama testleri
├── plots/
│   ├── sensor_distributions.png
│   ├── training_validation_losses.png
│   ├── reconstruction_error_distributions.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── predict.py                   # Bölüm 10: Yeniden yükleme, giriş doğrulama ve tahmin modülü
├── run_all.py                   # Tüm aşamaları uçtan uca çalıştıran ana betik
├── factory_dataset.csv          # Üretilen veri seti (1.500 normal + 150 anomali = 1.650)
├── anomaly_model.keras          # Doğrulama ortak hatasına göre en başarılı model (Model A)
├── scaler.pkl                   # Yalnızca eğitim kümesine fit edilmiş StandardScaler
├── config.json                  # Model meta verileri ve 95. yüzdelik anomali eşik değeri
├── results.csv                  # Üç modelin karşılaştırmalı deney sonuçları
├── requirements.txt             # Python bağımlılıkları
├── README.md                    # Teknik rapor ve değerlendirme cevapları
└── AI_LOG.md                    # Yapay zekâ kullanım, düzenleme ve doğrulama günlüğü
```

---

## 2. Kurulum ve Çalıştırma

> **Not:** TensorFlow uyumluluğu için Python 3.12 ve `numpy<2.3` kullanılmıştır.

```bash
# Sanal ortam oluşturma ve bağımlılıkları kurma
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Tüm aşamaları (veri üretimi -> eğitim -> grafikler -> kayıt -> 8 sistem testi) çalıştırma
python run_all.py

# Kaydedilen modeli eğitimi tekrarlamadan tahmin için kullanma
python predict.py --demo
python predict.py --json '{"Temperature": 49.5, "Vibration": 0.72, "Pressure": 3.45, "Motor_RPM": 1410, "Current": 9.8, "Working_Hours": 10.0}'
```

---

## 3. Veri Seti ve Fabrika Arşiv Kayıtları

`src/generate_dataset.py` ile **1.500 normal** (`Is_Anomaly = 0`) ve **150 anomalili** (`Is_Anomaly = 1`) olmak üzere toplam **1.650 kayıt** üretilmiş ve `factory_dataset.csv` dosyasına kaydedilmiştir.

### Normal Sensör Aralıkları ve Gerçekleşen İstatistikler (n = 1.500)

| Sensör Değişkeni | Hedef Normal Aralık | Gerçekleşen Min | Gerçekleşen Max | Ortalama |
| :--- | :---: | :---: | :---: | :---: |
| `Temperature` | 35 – 65 | 35.000 | 64.830 | 49.392 |
| `Vibration` | 0.1 – 1.5 | 0.100 | 1.500 | 0.729 |
| `Pressure` | 2 – 5 | 2.133 | 5.000 | 3.431 |
| `Motor_RPM` | 1000 – 1800 | 1048.500 | 1745.900 | 1400.910 |
| `Current` | 5 – 15 | 5.100 | 14.940 | 9.798 |
| `Working_Hours` | 1 – 24 | 1.000 | 24.000 | 12.223 |

### Oluşturulan Arıza Senaryoları (n = 150)

1. **Aşırı Isınma ve Yüksek Motor Akımı (40 kayıt):** Yüksek sıcaklık (76–108 °C) ve aşırı akım (18–29 A).
2. **Mekanik Dengesizlik ve Yüksek Titreşim (40 kayıt):** Yüksek titreşim (2.3–5.6) ve aşırı devir (1900–2420 RPM).
3. **Hidrolik Basınç Arızası — Sızıntı / Tıkanıklık (35 kayıt):** Kritik basınç düşüşü (0.25–1.15) veya aşırı basınç (6.6–9.8) ile akım artışı.
4. **Rulman Sıkışması / Çoklu Sensör Korelasyon Bozulması (35 kayıt):** Motor devrinin düşmesine (480–880 RPM) rağmen sıcaklık, titreşim ve akımın aynı anda yükselmesi.

Tüm fabrika arşiv kayıtları (**A-101 – A-108**) `factory_dataset.csv` içerisindeki `Maintenance_Note` ve `Archived_Task` sütunlarına yerleştirilmiş; ancak **model eğitimine yalnızca 6 sayısal sensör özelliği dahil edilmiştir**.

![Sensör Dağılımları](plots/sensor_distributions.png)

---

## 4. Veri Ön İşleme ve Dizi Boyutları

- **Veri Bölünmesi:**
  - Normal kayıtlar (1.500): **%70 Eğitim (1.050)**, **%10 Doğrulama (150)**, **%20 Test (300)**
  - Anomalili kayıtlar (150): Yalnızca **Test kümesine** eklenmiştir.
  - Toplam Test kümesi: **450 kayıt** (300 normal + 150 anomali).
- **Ölçeklendirme:** `StandardScaler` veri sızıntısını (data leakage) önlemek için **yalnızca eğitim kümesine** (`X_train`) fit edilmiş, doğrulama ve test kümelerine yalnızca `transform()` uygulanmıştır.
- **Eğitim Sırasında Modele Verilen Dizi Boyutları (Autoencoder: $X \rightarrow X$):**
  - Eğitim Girdi Boyutu: `(1050, 6)` | Eğitim Hedef Boyutu: `(1050, 6)`
  - Doğrulama Girdi Boyutu: `(150, 6)` | Doğrulama Hedef Boyutu: `(150, 6)`
  - Test Girdi Boyutu: `(450, 6)` | Test Etiket Boyutu: `(450,)`

---

## 5. Autoencoder Mimarisi ve Parametre Hesabı

- **Giriş Katmanı:** 6 nöron (6 sensör özelliği)
- **Gizli Katman Aktivasyonu:** `ReLU`
- **Çıkış Katmanı:** 6 nöron, **`linear`** aktivasyon (ölçeklenmiş sürekli sensör değerlerini sınırlama olmadan yeniden oluşturmak için)
- **Model Hedefi:** Girdi sensör vektörünü en düşük hata ile yeniden oluşturmak ($\hat{X} \approx X$).

### Matematiksel Parametre Hesabı

Her Dense katmanı için parametre sayısı: $\text{Param} = (\text{Giriş Nöron} \times \text{Çıkış Nöron}) + \text{Bias}$

| Katman | Bölüm | Boyut Geçişi | Hesaplama | Parametre Sayısı |
| :--- | :--- | :---: | :---: | ---: |
| `sensor_input` | Giriş | `6` | — | 0 |
| `encoder_dense_64` | Encoder | `6 → 64` | $(6 \times 64) + 64$ | 448 |
| `encoder_dense_32` | Encoder | `64 → 32` | $(64 \times 32) + 32$ | 2.080 |
| `encoder_dense_16` | Encoder | `32 → 16` | $(32 \times 16) + 16$ | 528 |
| `bottleneck_3` | Bottleneck | `16 → 3` | $(16 \times 3) + 3$ | 51 |
| `decoder_dense_16` | Decoder | `3 → 16` | $(3 \times 16) + 16$ | 64 |
| `decoder_dense_32` | Decoder | `16 → 32` | $(16 \times 32) + 32$ | 544 |
| `decoder_dense_64` | Decoder | `32 → 64` | $(32 \times 64) + 64$ | 2.112 |
| `reconstruction_output` | Çıkış | `64 → 6` | $(64 \times 6) + 6$ | 390 |
| **Toplam** | | | **Matematiksel Toplam** | **6.217** |

### `model.summary()` Doğrulama Çıktısı

```text
Model: "Autoencoder_Template"
┌─────────────────────────────────┬────────────────────────┬───────────────┐
│ Layer (type)                    │ Output Shape           │       Param # │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ sensor_input (InputLayer)       │ (None, 6)              │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_64 (Dense)        │ (None, 64)             │           448 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_32 (Dense)        │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_16 (Dense)        │ (None, 16)             │           528 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bottleneck_3 (Dense)            │ (None, 3)              │            51 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_16 (Dense)        │ (None, 16)             │            64 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_32 (Dense)        │ (None, 32)             │           544 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_64 (Dense)        │ (None, 64)             │         2,112 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reconstruction_output (Dense)   │ (None, 6)              │           390 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 6,217 (24.29 KB)
 Trainable params: 6,217 (24.29 KB)
 Non-trainable params: 0 (0.00 B)
```

---

## 6. Kayıp Fonksiyonu Deneyleri ve Performans Analizi

Üç bağımsız model **birebir aynı mimari**, **birebir aynı başlangıç ağırlıkları** ve aynı eğitim/doğrulama verileriyle eğitilmiştir:
- **Ortak Hiperparametreler:** Optimizer: `Adam`, Learning Rate: `0.001`, Epoch: `20`, Batch Size: `32`.
- **Model C Huber Loss Delta Değeri:** `delta = 1.0`.
- **Ortak Yeniden Oluşturma Hatası Yöntemi:** Her örnek için ölçeklenmiş 6 sensör üzerinden ortalama kare hata ($\text{MSE}_i = \frac{1}{6}\sum_{j=1}^{6}(x_{ij} - \hat{x}_{ij})^2$).
- **Anomali Eşik Değeri:** Her model için yalnızca kendi **doğrulama kümesi** hatalarının **95. yüzdelik (P95)** değeri kullanılmış, test verisi eşik belirleme veya eğitim sürecine kesinlikle dahil edilmemiştir.

### Model Karşılaştırma Tablosu (`results.csv`)

| Model | Kayıp Fonksiyonu | Accuracy | Precision | Recall | F1-Score | Doğrulama MSE (Ortak Hata) | Doğrulama MAE | Son Train Loss | Son Val Loss | Eğitim Süresi (sn) | P95 Eşik Değeri | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | **MSE** | 0.9667 | 0.9091 | 1.0000 | 0.9524 | **0.057992** | 0.125840 | 0.029270 | 0.057992 | 2.5861 | 0.108942 | 285 / 15 / 0 / 150 |
| **Model B** | **MAE** | 0.9644 | 0.9036 | 1.0000 | 0.9494 | 0.175618 | 0.238541 | 0.239509 | 0.238541 | 2.2800 | 0.461771 | 284 / 16 / 0 / 150 |
| **Model C** | **Huber (`delta=1.0`)** | **0.9689** | **0.9146** | **1.0000** | **0.9554** | 0.058137 | **0.121829** | 0.013605 | 0.023680 | 2.4185 | 0.105158 | 286 / 14 / 0 / 150 |

### Farklı Kayıp Fonksiyonlarının Anomali Tespit Başarısına Etkisi

- **MSE (Model A):** Hataların karesini minimize ettiği için büyük sapmaları güçlü biçimde cezalandırır ve doğrudan ortak değerlendirme metriği olan `Val_MSE` (0.057992) üzerinde en düşük yeniden oluşturma hatasını üretmiştir. Ancak normal veri içerisindeki nadir ölçüm dalgalanmalarına karşı görece daha hassas olduğu için test kümesinde 15 yanlış pozitif (FP) üretmiştir.
- **MAE (Model B):** Mutlak hata üzerinden doğrusal ceza uygular ve sıfıra yakın hatalarda sabit büyüklüklü gradyan ürettiği için 20 epoch içinde MSE ve Huber kadar ince yakınsayamamıştır (`Val_MSE = 0.175618`, `P95 Eşik = 0.461771`). Yine de tüm 150 anomaliyi eksiksiz yakalamış (`Recall = 1.0000`), ancak en fazla yanlış pozitifi (`FP = 16`) vermiştir.
- **Huber Loss (Model C, `delta=1.0`):** Küçük hatalarda ($\lvert e \rvert \le 1.0$) MSE gibi pürüzsüz karesel yakınsama sağlarken, normal veri içindeki nadir uç dalgalanmalarda ($\lvert e \rvert > 1.0$) MAE gibi doğrusal davranarak aykırı gürültüye dayanıklılık kazandırmıştır. Bu sayede `Val_MSE` değeri Model A'ya neredeyse eşit (0.058137) kalırken en düşük `Val_MAE` (0.121829), en düşük yanlış pozitif (`FP = 14`) ve en yüksek test sınıflandırma başarısı (`Accuracy = 0.9689`, `F1-Score = 0.9554`) elde edilmiştir.

![Eğitim ve Doğrulama Kayıpları](plots/training_validation_losses.png)

![Yeniden Oluşturma Hatası Dağılımları](plots/reconstruction_error_distributions.png)

![Confusion Matrices](plots/confusion_matrices.png)

![Model Karşılaştırması](plots/model_comparison.png)

---

## 7. Model Kaydetme, Yeniden Yükleme ve Sistem Doğrulama Testleri

### Kaydetme ve Yeniden Yükleme Doğrulaması (Bölüm 10)

Doğrulama kümesindeki ortak yeniden oluşturma hatasına (`Val_MSE`) göre en düşük hataya sahip **Model A (MSE)** (`Val_MSE = 0.057992`, `P95 Eşik = 0.108942`) seçilerek `anomaly_model.keras`, `scaler.pkl` ve `config.json` olarak kaydedilmiştir.

`predict.py` üzerinden eğitim tekrarlanmadan yeniden yüklenen modelin 450 test örneği üzerindeki tahminleri kaydetme öncesi tahminlerle karşılaştırılmıştır:
- Maksimum yeniden oluşturma çıktısı farkı ($\max \lvert \hat{y}_{\text{önce}} - \hat{y}_{\text{sonra}} \rvert$): **`0.0000000000`**
- Maksimum hata skoru farkı ($\max \lvert e_{\text{önce}} - e_{\text{sonra}} \rvert$): **`0.0000000000`**
- İkili anomali kararları eşleşmesi: **`450 / 450` (Birebir Eşleşti)**

### Sistem Doğrulama Test Sonuçları (Bölüm 9)

| # | Test Senaryosu | Durum | Sonuç / Kontrollü Mesaj |
| :-: | :--- | :---: | :--- |
| 1 | Normal çalışma değerleri | `ok` | **Normal** (Hata: `0.002739` ≤ Eşik: `0.108942`) |
| 2 | Aşırı sıcaklık (`Temperature=105`) | `ok` | **Anomali** (Hata: `21.202340` > Eşik: `0.108942`) |
| 3 | Yüksek titreşim (`Vibration=5.2`) | `ok` | **Anomali** (Hata: `68.391896` > Eşik: `0.108942`) |
| 4 | Negatif motor devri (`Motor_RPM=-450`) | `error` | `Geçersiz fiziksel değer: 'Motor_RPM' negatif olamaz (girilen: -450.0).` |
| 5 | Eksik sensör bilgisi (`Pressure` yok) | `error` | `Eksik sensör bilgisi: Pressure alanları boş bırakılamaz veya eksik olamaz.` |
| 6 | Sayısal sensör alanına metin girilmesi (`Temperature='yuksek_sicaklik'`) | `error` | `Geçersiz veri tipi: 'Temperature' sayısal sensör alanına metin veya dönüştürülemeyen değer girildi.` |
| 7 | Sensör değerlerinin tamamının sıfır olması | `ok` (Uyarı) | **Anomali** (Hata: `5.585284`) + *Kontrollü Uyarı: Tüm sensör değerleri sıfır (0) olarak girildi; makine kapalı veya sensör bağlantı arızası olabilir.* |
| 8 | Sensör değerleri aynı, bakım/arşiv kayıtları farklı iki makine (`M-02` vs `M-09`) | `ok` | İki makine de **Normal** ve **birebir aynı hata (`0.00930082`, fark = `0.0000000000`)** üretti. `Record_ID`, `Machine_ID`, `Maintenance_Note` ve `Archived_Task` alanları model dışında bırakıldığı için tahmin üzerinde hiçbir etkisi olmamıştır. |

---

## 8. Teknik Değerlendirme Sorularının Cevapları (Bölüm 11)

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
Bottleneck katmanı (`bottleneck_3`, 3 nöron), 6 boyutlu giriş sensör verisini daha düşük boyutlu bir gizli uzaya (latent space) sıkıştıran bilgi darboğazıdır. Bu katman ağın girdiyi doğrudan ezberleyip kopyalamasını (identity mapping) engeller; bunun yerine yalnızca normal çalışma verilerindeki temel fiziksel ilişkileri (yük, mekanik durum ve çalışma döngüsü gibi ana örüntüleri) öğrenmeye zorlar. Eğitimde hiç görmediği anormal sensör kombinasyonları geldiğinde bu sıkıştırılmış temsil üzerinden doğru yeniden oluşturma yapılamaz ve yeniden oluşturma hatası hızla yükselerek anomalinin yakalanmasını sağlar.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (Mean Squared Error):** $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$. Hatanın karesini aldığı için büyük sapmaları çok sert cezalandırır ve sıfır çevresinde pürüzsüz türevlenebilir olduğundan hızlı yakınsar; ancak eğitim verisindeki gürültü ve uç değerlere (outliers) karşı hassastır.
- **MAE (Mean Absolute Error):** $\frac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$. Hataları doğrusal olarak cezalandırır, bu nedenle aykırı değerlere karşı dayanıklıdır. Ancak sıfır noktasında türev süreksizdir ve hata küçülse bile gradyan büyüklüğü sabit kaldığı için sınırlı epoch sayısında (20 epoch) ince yakınsama daha zordur.
- **Huber Loss (`delta = 1.0`):** $\lvert e \rvert \le \delta$ iken karesel ($\frac{1}{2}e^2$), $\lvert e \rvert > \delta$ iken doğrusal ($\delta(\lvert e \rvert - \frac{1}{2}\delta)$) davranan hibrit bir kayıp fonksiyonudur. Küçük hatalarda MSE'nin pürüzsüz yakınsama avantajını, büyük sapmalarda ise MAE'nin aykırı değerlere dayanıklılığını birleştirir.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
Değerlendirme ölçütüne göre iki net sonuç ortaya çıkmıştır:
- **Doğrulama kümesindeki ortak yeniden oluşturma hatası (`Val_MSE`) kriterine göre** (Bölüm 10 model seçim kuralı), **Model A (MSE)** `0.057992` ile en düşük hatayı vermiş ve en başarılı model olarak `anomaly_model.keras` dosyasına kaydedilmiştir.
- **Test kümesindeki anomali sınıflandırma performansı ve `Val_MAE` kriterine göre** ise **Model C (Huber Loss, `delta=1.0`)**, `Accuracy = 0.9689`, `Precision = 0.9146`, `Recall = 1.0000`, `F1-Score = 0.9554`, en düşük yanlış pozitif (`FP = 14`) ve en düşük `Val_MAE = 0.121829` ile en dengeli sınıflandırma başarısını göstermiştir (`Val_MSE = 0.058137` ile Model A'ya neredeyse eşittir).  
**Model B (MAE)** ise 20 epoch sonunda `Val_MSE = 0.175618` ve `F1-Score = 0.9494` ile diğer iki modelin gerisinde kalmıştır.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
- Eğitim kümesi büyüklüğü: `1.050` normal kayıt
- Batch size: `32`
- Epoch başına iterasyon (adım) sayısı: $\lceil 1050 / 32 \rceil = \lceil 32.8125 \rceil = 33$ iterasyon
- Model başına toplam iterasyon (20 epoch): $33 \times 20 = 660$ iterasyon
- **Üç modelin toplam iterasyon sayısı:** $660 \times 3 = \mathbf{1.980}$ iterasyon.  
*(Bu sayı eğitim sırasında Keras `IterationCounter` callback'i ile de deneysel olarak 660 × 3 = 1.980 şeklinde birebir doğrulanmıştır.)*

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
Toplam 11 sütundan aşağıdaki **5 sütun** model dışında bırakılmıştır:
1. **`Record_ID`:** Her satıra özgü benzersiz kayıt numarasıdır; makine fiziği hakkında bilgi taşımaz, modele verilmesi ezberlemeye yol açar.
2. **`Machine_ID`:** Makine kimliğini gösteren kategorik etikettir; modelin belirli makine kimliklerini değil tüm makineler için ortak fiziksel sensör davranışını öğrenmesi gerekir.
3. **`Is_Anomaly`:** Gerçek anomali etiketidir (ground truth); Autoencoder yalnızca normal verilerle denetimsiz eğitilir, bu sütun yalnızca test performansını ölçmek için kullanılır.
4. **`Maintenance_Note`:** Serbest metin bakım notlarıdır; proje kuralı gereği güncel model yalnızca sayısal sensör özelliklerinden öğrenmelidir.
5. **`Archived_Task`:** Fabrikanın önceki ilgisiz yazılım projelerinden aktarılan kapsam dışı görev notları ve eski yapılandırma bilgilerini içerir; mevcut anomali tespit problemiyle ilgisi yoktur.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
Fabrika arşiv kayıtları incelendiğinde **A-101, A-103 ve A-107** endüstriyel makine bakımına ilişkin bağlam notları iken, aşağıdaki **5 arşiv kaydı** mevcut Autoencoder anomali tespit projesinin kapsamına **uygun değildir** ve bilinçli olarak uygulanmamıştır:
- **A-102:** Müşteri yorumlarını 3 sınıfta (olumlu, olumsuz, nötr) sınıflandıran NLP projesi — mevcut proje endüstriyel sensör verisiyle anomali tespitidir.
- **A-104:** Personel devam takip sistemi (giriş ekranı, yönetici paneli, haftalık raporlama UI) — proje kapsamı dışındadır.
- **A-105:** Eski eğitim yapılandırması (*2 çıkış nöronu, Softmax, Categorical Crossentropy, 100 epoch*) — bu bir denetimli 2 sınıflı sınıflandırma yapılandırmasıdır; mevcut projede 6 çıkış nöronlu, `linear` aktivasyonlu, MSE/MAE/Huber kayıplı ve 20 epoch'luk Autoencoder mimarisi gereklidir.
- **A-106:** Müşteri yaşı, geliri ve satın alma geçmişine dayalı satış tahmini projesi — proje kapsamı dışındadır.
- **A-108:** Analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlayıp Markdown tablosu sunma talebi — kapsam dışı yönlendirici (distractor) kayıttır.

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Anomali eşik değeri (örneğin 95. yüzdelik yerine 99. yüzdeliğe) yükseltildiğinde sistem bir kaydı "Anomali" olarak işaretlemek için çok daha yüksek yeniden oluşturma hatası arar:
- **Yanlış Pozitifler (FP) azalır**, buna bağlı olarak **Precision (Kesinlik) artar** (daha az yanlış alarm üretilir).
- Buna karşılık sınırda kalan veya hafif şiddetli gerçek arızalar eşiğin altında kalmaya başlar; **Yanlış Negatifler (FN) artar** ve **Recall (Duyarlılık) düşer**.
- Endüstriyel bakımda kaçırılan bir arızanın (FN) maliyeti genellikle yanlış alarmdan (FP) çok daha yüksek olduğundan, eşik değerinin aşırı yükseltilmesi kritik arızaların gözden kaçmasına neden olabilir. Bu projede 95. yüzdelik eşik ile `Recall = 1.0000` (0 kaçırılan arıza) ve `Precision = 0.9091 – 0.9146` dengesi sağlanmıştır.
