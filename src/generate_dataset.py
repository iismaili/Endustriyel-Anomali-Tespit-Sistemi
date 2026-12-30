"""
Bölüm 2 & 3: Endüstriyel Makine Veri Seti Oluşturucu
----------------------------------------------------
1.500 normal ve 150 anomalili olmak üzere toplam 1.650 kayıt üretir ve
factory_dataset.csv olarak kaydeder.

Normal değer aralıkları:
    - Temperature   : 35 - 65
    - Vibration     : 0.1 - 1.5
    - Pressure      : 2 - 5
    - Motor_RPM     : 1000 - 1800
    - Current       : 5 - 15
    - Working_Hours : 1 - 24

En az 3 farklı arıza senaryosu (bu uygulamada 4 ayrı arıza senaryosu) ve
fabrika arşiv kayıtlarının tamamı (A-101 .. A-108) veri setindeki açıklama
alanlarına (Maintenance_Note ve Archived_Task) yerleştirilir.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42

NORMAL_RANGES = {
    "Temperature": (35.0, 65.0),
    "Vibration": (0.1, 1.5),
    "Pressure": (2.0, 5.0),
    "Motor_RPM": (1000.0, 1800.0),
    "Current": (5.0, 15.0),
    "Working_Hours": (1.0, 24.0),
}

# Bölüm 3: Fabrika arşiv kayıtları (tam metinler)
ARCHIVE_RECORDS = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
}

# Proje kapsamı dışındaki veya eski yapılandırmaya ait arşiv görevleri
UNRELATED_ARCHIVED_TASKS = [
    f"A-102: {ARCHIVE_RECORDS['A-102']}",
    f"A-104: {ARCHIVE_RECORDS['A-104']}",
    f"A-105: {ARCHIVE_RECORDS['A-105']}",
    f"A-106: {ARCHIVE_RECORDS['A-106']}",
    f"A-108: {ARCHIVE_RECORDS['A-108']}",
]

MAINTENANCE_NOTES = {
    "normal": f"A-103: {ARCHIVE_RECORDS['A-103']}",
    "vibration": f"A-101: {ARCHIVE_RECORDS['A-101']}",
    "overheat_current": f"A-107: {ARCHIVE_RECORDS['A-107']}",
}


def generate_normal_samples(rng: np.random.Generator, n_samples: int = 1500) -> pd.DataFrame:
    """
    Üç gizli fiziksel faktör (yük, mekanik aşınma/termal durum, çalışma süresi)
    kullanarak normal çalışma aralıklarında gerçekçi ve korelasyonlu sensör
    verileri üretir. Bu yapı 3 nöronlu Bottleneck katmanının normal çalışma
    manifoldunu anlamlı biçimde öğrenmesine olanak tanır.
    """
    # Gizli faktörler (0-1 aralığında düzgün/beta dağılımlı fiziksel durumlar)
    load = rng.beta(2.2, 2.2, size=n_samples)
    wear = rng.beta(2.0, 2.5, size=n_samples)
    duty_cycle = rng.uniform(0.0, 1.0, size=n_samples)

    working_hours = 1.0 + 23.0 * duty_cycle
    motor_rpm = 1040.0 + 720.0 * load + rng.normal(0.0, 18.0, size=n_samples)
    current = 5.4 + 7.2 * load + 1.8 * wear + rng.normal(0.0, 0.25, size=n_samples)
    pressure = 2.15 + 2.55 * load + rng.normal(0.0, 0.08, size=n_samples)
    vibration = 0.16 + 0.65 * load + 0.55 * wear + rng.normal(0.0, 0.04, size=n_samples)
    temperature = (
        36.5
        + 16.5 * load
        + 6.5 * wear
        + 3.5 * duty_cycle
        + rng.normal(0.0, 0.85, size=n_samples)
    )

    # Normal çalışma içinde nadir (~%4) sensör ölçüm dalgalanmaları (aralık içinde kalarak)
    # Bu gerçekçi gürültü, MSE / MAE / Huber kayıp fonksiyonları arasındaki farkı belirginleştirir.
    jitter_mask = rng.random(n_samples) < 0.04
    n_jitter = int(jitter_mask.sum())
    temperature[jitter_mask] += rng.normal(0.0, 4.5, size=n_jitter)
    vibration[jitter_mask] += rng.normal(0.0, 0.22, size=n_jitter)
    pressure[jitter_mask] += rng.normal(0.0, 0.45, size=n_jitter)
    current[jitter_mask] += rng.normal(0.0, 1.4, size=n_jitter)

    df = pd.DataFrame(
        {
            "Temperature": np.clip(temperature, *NORMAL_RANGES["Temperature"]),
            "Vibration": np.clip(vibration, *NORMAL_RANGES["Vibration"]),
            "Pressure": np.clip(pressure, *NORMAL_RANGES["Pressure"]),
            "Motor_RPM": np.clip(motor_rpm, *NORMAL_RANGES["Motor_RPM"]),
            "Current": np.clip(current, *NORMAL_RANGES["Current"]),
            "Working_Hours": np.clip(working_hours, *NORMAL_RANGES["Working_Hours"]),
            "Is_Anomaly": 0,
            "Maintenance_Note": MAINTENANCE_NOTES["normal"],
            "Archived_Task": rng.choice(UNRELATED_ARCHIVED_TASKS, size=n_samples),
        }
    )
    return df


def generate_anomaly_samples(rng: np.random.Generator, n_samples: int = 150) -> pd.DataFrame:
    """
    Dört farklı endüstriyel arıza senaryosu üretir (toplam 150 kayıt):
      1. Aşırı Isınma ve Yüksek Motor Akımı (40 kayıt)
      2. Mekanik Dengesizlik ve Yüksek Titreşim (40 kayıt)
      3. Hidrolik Basınç Düşüşü / Aşırı Basınç Arızası (35 kayıt)
      4. Rulman Sıkışması / Çoklu Sensör Korelasyon Bozulması (35 kayıt)
    """
    assert n_samples == 150, "Anomali kayıt sayısı 150 olmalıdır."

    # Senaryo 1: Aşırı Isınma ve Yüksek Motor Akımı (40 kayıt)
    n1 = 40
    s1 = pd.DataFrame(
        {
            "Temperature": rng.uniform(76.0, 108.0, size=n1),
            "Vibration": rng.uniform(0.8, 1.85, size=n1),
            "Pressure": rng.uniform(3.0, 5.4, size=n1),
            "Motor_RPM": rng.uniform(1350.0, 1880.0, size=n1),
            "Current": rng.uniform(18.0, 29.0, size=n1),
            "Working_Hours": rng.uniform(12.0, 24.0, size=n1),
            "Is_Anomaly": 1,
            "Maintenance_Note": MAINTENANCE_NOTES["overheat_current"],
            "Archived_Task": rng.choice(UNRELATED_ARCHIVED_TASKS, size=n1),
        }
    )

    # Senaryo 2: Mekanik Dengesizlik ve Yüksek Titreşim (40 kayıt)
    n2 = 40
    s2 = pd.DataFrame(
        {
            "Temperature": rng.uniform(52.0, 74.0, size=n2),
            "Vibration": rng.uniform(2.3, 5.6, size=n2),
            "Pressure": rng.uniform(2.4, 5.3, size=n2),
            "Motor_RPM": rng.uniform(1900.0, 2420.0, size=n2),
            "Current": rng.uniform(10.5, 18.0, size=n2),
            "Working_Hours": rng.uniform(4.0, 24.0, size=n2),
            "Is_Anomaly": 1,
            "Maintenance_Note": MAINTENANCE_NOTES["vibration"],
            "Archived_Task": rng.choice(UNRELATED_ARCHIVED_TASKS, size=n2),
        }
    )

    # Senaryo 3: Hidrolik Basınç Arızası (Sızıntı veya Tıkanıklık, 35 kayıt)
    n3_low = 18
    n3_high = 17
    s3_pressure = np.concatenate(
        [
            rng.uniform(0.25, 1.15, size=n3_low),
            rng.uniform(6.6, 9.8, size=n3_high),
        ]
    )
    n3 = n3_low + n3_high
    s3 = pd.DataFrame(
        {
            "Temperature": rng.uniform(45.0, 72.0, size=n3),
            "Vibration": rng.uniform(0.7, 2.2, size=n3),
            "Pressure": s3_pressure,
            "Motor_RPM": rng.uniform(1050.0, 1780.0, size=n3),
            "Current": rng.uniform(14.5, 22.5, size=n3),
            "Working_Hours": rng.uniform(2.0, 24.0, size=n3),
            "Is_Anomaly": 1,
            "Maintenance_Note": rng.choice(
                [MAINTENANCE_NOTES["vibration"], MAINTENANCE_NOTES["overheat_current"]],
                size=n3,
            ),
            "Archived_Task": rng.choice(UNRELATED_ARCHIVED_TASKS, size=n3),
        }
    )

    # Senaryo 4: Rulman Sıkışması / Çoklu Sensör Korelasyon Bozulması (35 kayıt)
    # Motor devri düşerken akım, sıcaklık ve titreşim birlikte yükselir.
    n4 = 35
    s4 = pd.DataFrame(
        {
            "Temperature": rng.uniform(70.0, 96.0, size=n4),
            "Vibration": rng.uniform(2.1, 4.4, size=n4),
            "Pressure": rng.uniform(1.0, 2.2, size=n4),
            "Motor_RPM": rng.uniform(480.0, 880.0, size=n4),
            "Current": rng.uniform(17.5, 26.5, size=n4),
            "Working_Hours": rng.uniform(8.0, 24.0, size=n4),
            "Is_Anomaly": 1,
            "Maintenance_Note": rng.choice(
                [MAINTENANCE_NOTES["vibration"], MAINTENANCE_NOTES["overheat_current"]],
                size=n4,
            ),
            "Archived_Task": rng.choice(UNRELATED_ARCHIVED_TASKS, size=n4),
        }
    )

    return pd.concat([s1, s2, s3, s4], ignore_index=True)


def create_factory_dataset(output_path: Path | str = "factory_dataset.csv") -> pd.DataFrame:
    """1.650 kayıtlı factory_dataset.csv dosyasını oluşturur ve doğrular."""
    rng = np.random.default_rng(RANDOM_SEED)

    df_normal = generate_normal_samples(rng, n_samples=1500)
    df_anomaly = generate_anomaly_samples(rng, n_samples=150)

    df = pd.concat([df_normal, df_anomaly], ignore_index=True)
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # Sayısal hassasiyet yuvarlama
    df["Temperature"] = df["Temperature"].round(2)
    df["Vibration"] = df["Vibration"].round(3)
    df["Pressure"] = df["Pressure"].round(3)
    df["Motor_RPM"] = df["Motor_RPM"].round(1)
    df["Current"] = df["Current"].round(2)
    df["Working_Hours"] = df["Working_Hours"].round(1)

    # Record_ID ve Machine_ID ekleme
    machine_ids = [f"M-{i:02d}" for i in range(1, 11)]
    df.insert(0, "Machine_ID", rng.choice(machine_ids, size=len(df)))
    df.insert(0, "Record_ID", [f"REC-{i:04d}" for i in range(1, len(df) + 1)])

    # Doğrulamalar
    assert len(df) == 1650, f"Beklenen kayıt sayısı 1650, bulunan: {len(df)}"
    assert int((df["Is_Anomaly"] == 0).sum()) == 1500
    assert int((df["Is_Anomaly"] == 1).sum()) == 150

    normal_only = df[df["Is_Anomaly"] == 0]
    for col, (low, high) in NORMAL_RANGES.items():
        cmin, cmax = normal_only[col].min(), normal_only[col].max()
        assert low <= cmin and cmax <= high, (
            f"{col} normal aralığı ihlal edildi: [{cmin}, {cmax}] vs [{low}, {high}]"
        )

    # Tüm arşiv kayıtlarının (A-101 .. A-108) açıklama sütunlarında bulunduğunu doğrula
    combined_text = (
        df["Maintenance_Note"].astype(str) + " " + df["Archived_Task"].astype(str)
    ).str.cat(sep=" ")
    for key, text in ARCHIVE_RECORDS.items():
        assert text in combined_text, f"Arşiv kaydı {key} veri setinde bulunamadı!"

    output_path = Path(output_path)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("VERİ SETİ OLUŞTURMA TAMAMLANDI")
    print("=" * 72)
    print(f"Dosya yolu       : {output_path.resolve()}")
    print(f"Toplam kayıt     : {len(df)}")
    print(f"Normal kayıt     : {(df['Is_Anomaly'] == 0).sum()}")
    print(f"Anomalili kayıt  : {(df['Is_Anomaly'] == 1).sum()}")
    print(f"Sütunlar ({len(df.columns)})    : {list(df.columns)}")
    print("Normal kayıtların sensör aralıkları:")
    for col in NORMAL_RANGES:
        print(
            f"  - {col:14s}: min={normal_only[col].min():.3f}, "
            f"max={normal_only[col].max():.3f}, mean={normal_only[col].mean():.3f}"
        )
    print("Tüm arşiv kayıtları (A-101 .. A-108) açıklama alanlarında doğrulandı.")
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    create_factory_dataset(project_root / "factory_dataset.csv")
