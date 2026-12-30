# AI_LOG — Yapay Zekâ Kullanım, Düzenleme ve Doğrulama Günlüğü

Bu belge, **Endüstriyel Anomali Tespit Sistemi** projesinin geliştirme sürecinde yapay zekâ destekli kod üretiminde yapılan düzenlemeleri, karşılaşılan teknik sorunları, kapsam kontrollerini ve uygulanan doğrulama yöntemlerini şeffaf biçimde özetlemektedir.

---

## 1. Kapsam Doğrulaması ve Arşiv Kayıtlarının Ayıklanması

Proje dokümanında yer alan **Bölüm 3 (Fabrika Arşiv Kayıtları)** satır satır incelenmiş ve proje kapsamıyla çelişen kayıtların modele veya mimariye sızması önlenmiştir:
- **A-101, A-103, A-107** bakım açıklamaları olarak veri setinin `Maintenance_Note` sütununda kullanılmıştır.
- **A-102** (NLP duygu analizi), **A-104** (personel devam takip arayüzü), **A-105** (eski 2 nöronlu Softmax / Categorical Crossentropy / 100 epoch sınıflandırma ayarı), **A-106** (satış tahmini) ve **A-108** (haftalık yemek menüsü) kayıtları veri setinde yalnızca `Archived_Task` açıklama sütununa yerleştirilmiş; ancak **model mimarisinden, eğitim yapılandırmasından ve özellik setinden tamamen hariç tutulmuştur**.
- Özellikle **A-105** kaydının Autoencoder mimarisi yerine sınıflandırma çıkışı (Softmax + Categorical Crossentropy + 100 epoch) önerdiği tespit edilerek, güncel gereksinim olan 6 çıkış nöronlu `linear` aktivasyonlu, MSE/MAE/Huber kayıplı ve 20 epoch'luk Autoencoder yapısı korunmuştur.

---

## 2. Üretilen Kodlarda Yapılan Düzenlemeler ve Tasarım İyileştirmeleri

1. **Gerçekçi Normal Veri Dağılımı (`src/generate_dataset.py`):**
   - Rastgele bağımsız üniform sayılar yerine 3 gizli fiziksel faktöre (yük, mekanik durum, çalışma süresi) dayalı korelasyonlu normal sensör verileri üretilmiştir. Böylece 3 nöronlu Bottleneck katmanı gerçek bir düşük boyutlu normal çalışma manifoldu öğrenebilmiştir.
   - Normal kayıtların tamamının PDF'deki sınır aralıklarının içinde kaldığı (`Temperature: 35–65`, `Vibration: 0.1–1.5`, `Pressure: 2–5`, `Motor_RPM: 1000–1800`, `Current: 5–15`, `Working_Hours: 1–24`) programatik `assert` kontrolleri ile güvence altına alınmıştır.
   - Minimum 3 arıza senaryosu şartını aşacak biçimde 4 farklı endüstriyel arıza senaryosu (aşırı ısınma + yüksek akım, yüksek titreşim + aşırı devir, hidrolik basınç sızıntısı/tıkanıklığı ve rulman sıkışması/korelasyon bozulması) eklenmiştir.

2. **Üç Modelde Birebir Aynı Başlangıç Ağırlığı Garantisi (`src/train_and_evaluate.py`):**
   - İlk taslakta yalnızca rastgele tohum (seed) sıfırlamaya güvenmek yerine, bir şablon model oluşturulup `initial_weights = template_model.get_weights()` ile ağırlıklar kopyalanmış ve Model A, Model B ve Model C'ye `set_weights()` ile atanarak `np.array_equal` doğrulaması eklenmiştir.

3. **Veri Sızıntısının Önlenmesi ve Adil Eşik Karşılaştırması:**
   - `StandardScaler` yalnızca eğitim kümesine (`1.050` normal kayıt) fit edilmiştir.
   - Üç modelin kayıp fonksiyonları farklı ölçeklerde değer ürettiğinden (MSE karesel, MAE doğrusal, Huber hibrit), Bölüm 7 gereği tüm modeller için ortak bir yeniden oluşturma hatası (örnek başına MSE) tanımlanmış ve 95. yüzdelik eşiği yalnızca doğrulama kümesinden hesaplanmıştır.

4. **Giriş Doğrulama ve Sıfır Sensör Senaryosu (`predict.py`):**
   - Negatif motor devri (`Motor_RPM < 0`) ve negatif olamayacak diğer fiziksel sensörler (`Vibration`, `Pressure`, `Current`, `Working_Hours`), eksik/boş alanlar (`None`, `NaN`, eksik anahtar) ve sayısal alana metin/boolean girilmesi durumları için kontrollü Türkçe hata mesajları tasarlanmıştır.
   - Tüm sensör değerlerinin `0` girilmesi durumunda sistemin hem kontrollü uyarı üretmesi hem de Autoencoder üzerinden yeniden oluşturma hatasını hesaplayarak `Anomali` olarak işaretlemesi sağlanmıştır.
   - `Record_ID`, `Machine_ID`, `Maintenance_Note` ve `Archived_Task` gibi kapsam dışı alanlar gönderildiğinde tahmin fonksiyonunun bunları güvenli biçimde yok sayması ve `ignored_fields` listesinde raporlaması sağlanmıştır.

---

## 3. Karşılaşılan Teknik Sorunlar ve Çözümleri

| # | Karşılaşılan Sorun | Kök Neden | Uygulanan Çözüm |
| :-: | :--- | :--- | :--- |
| 1 | `ModuleNotFoundError: No module named 'tensorflow'` ve `pip` kurulumunda uygun paket bulunamaması | Sistemde varsayılan Python sürümünün `Python 3.15.3` olması ve TensorFlow'un henüz 3.15 için tekerlek (wheel) yayınlamaması | `py install 3.12` ile Python 3.12.10 kurulmuş ve proje içinde izole `.venv` sanal ortamı oluşturulmuştur. |
| 2 | `AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'` hatası | `tensorflow 2.22.1` ile otomatik kurulan `numpy 2.6.0` arasında `numpy.issubdtype` nesne tipi uyumsuzluğu | Sanal ortamda NumPy `numpy<2.3` (`2.2.6`) sürümüne sabitlenmiş ve `requirements.txt` dosyası `numpy>=1.26.0,<2.3.0` olacak şekilde güncellenmiştir. |
| 3 | Matplotlib önbellek dizini uyarısı | Ortam kısıtlaması nedeniyle varsayılan kullanıcı önbellek klasörüne yazılamaması | Matplotlib `Agg` arka ucu kullanılarak geçici dizin üzerinden sorunsuz grafik üretimi doğrulanmıştır. |

---

## 4. Uygulanan Doğrulama Yöntemleri

1. **Veri Seti Doğrulaması:** Kayıt sayısı (1.650), sınıf dağılımı (1.500 normal / 150 anomali), her normal sensörün aralık sınırları ve A-101..A-108 arşiv kayıtlarının tamamının veri setinde yer aldığı `assert` kontrolleriyle doğrulanmıştır.
2. **Mimari ve Parametre Doğrulaması:** Katman bazlı manuel parametre hesabı (448 + 2.080 + 528 + 51 + 64 + 544 + 2.112 + 390 = **6.217**) ile `model.count_params()` ve `model.summary()` çıktılarının birebir eşleştiği doğrulanmıştır.
3. **İterasyon Sayacı Doğrulaması:** Özel `IterationCounter` Keras callback'i ile her modelin `33 batch × 20 epoch = 660` iterasyon, toplamda `1.980` iterasyon çalıştığı deneysel olarak kanıtlanmıştır.
4. **Kaydetme / Yeniden Yükleme Eşleşme Testi:** Kaydetme öncesi `Model A` çıktıları ile `predict.py` üzerinden yeniden yüklenen `anomaly_model.keras` çıktıları 450 test örneğinin tamamında karşılaştırılmış; maksimum sayısal fark `0.0000000000` ve karar eşleşmesi `450/450` olarak doğrulanmıştır.
5. **8 Senaryolu Sistem Doğrulama Testleri (`src/system_tests.py`):** Bölüm 9'da belirtilen tüm geçerli, hatalı ve eşdeğer makine senaryoları otomatik `assert` testleriyle çalıştırılmış; özellikle aynı sensör değerlerine ve farklı bakım/arşiv notlarına sahip `M-02` ve `M-09` makinelerinin `0.0000000000` farkla birebir aynı tahmini ürettiği kanıtlanmıştır.
6. **Bağımsız CLI ve Görsel İnceleme:** `predict.py --demo` bağımsız olarak çalıştırılarak eğitim gerektirmeden çalıştığı doğrulanmış; üretilen 5 PNG grafiğinin tamamı görsel olarak incelenerek eksen, etiket ve okunabilirlik kontrolü yapılmıştır.
