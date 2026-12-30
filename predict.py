"""
Bölüm 10: Kaydedilen Modeli Yeniden Yükleyerek Tahmin Modülü (predict.py)
-------------------------------------------------------------------------
Eğitim işlemini tekrarlamadan `anomaly_model.keras`, `scaler.pkl` ve
`config.json` dosyalarını yükler, giriş doğrulaması yapar ve endüstriyel
sensör verileri için anomali tespiti gerçekleştirir.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_FEATURE_COLUMNS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

NON_NEGATIVE_SENSORS = {
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
}


class AnomalyDetector:
    """Kaydedilmiş Autoencoder modelini yükleyip tahmin yapan sınıf."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        scaler_path: Path | str | None = None,
        config_path: Path | str | None = None,
    ) -> None:
        self.config_path = Path(config_path) if config_path else PROJECT_ROOT / "config.json"
        if not self.config_path.exists():
            raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        self.model_path = (
            Path(model_path)
            if model_path
            else PROJECT_ROOT / self.config.get("model_path", "anomaly_model.keras")
        )
        self.scaler_path = (
            Path(scaler_path)
            if scaler_path
            else PROJECT_ROOT / self.config.get("scaler_path", "scaler.pkl")
        )

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {self.model_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Ölçeklendirme nesnesi bulunamadı: {self.scaler_path}")

        self.feature_columns: list[str] = self.config.get(
            "feature_columns", DEFAULT_FEATURE_COLUMNS
        )
        self.threshold: float = float(self.config["threshold"])
        self.best_model_name: str = str(self.config.get("best_model_name", "Unknown"))

        # Eğitim yapmadan yalnızca kaydedilen nesneleri yükle
        self.model = keras.models.load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def validate_sample(self, sample: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """
        Giriş sözlüğünü doğrular:
          - Eksik sensör alanları / None / NaN
          - Sayısal alana metin veya boolean girilmesi
          - Sonsuz (inf) değerler
          - Fiziksel olarak geçersiz negatif değerler (ör. negatif Motor_RPM)
          - Tüm sensör değerlerinin sıfır olması (kontrollü uyarı ile anomali analizi)
        Model kapsamı dışındaki alanlar (Record_ID, Machine_ID, Maintenance_Note,
        Archived_Task vb.) tespit edilir ve model girdisine dahil edilmez.
        """
        if not isinstance(sample, dict):
            return False, {
                "status": "error",
                "error_type": "INVALID_INPUT_FORMAT",
                "message": "Geçersiz giriş formatı: Sensör verileri sözlük (dict) olmalıdır.",
            }

        missing_fields: list[str] = []
        cleaned_values: dict[str, float] = {}
        ignored_fields = [k for k in sample.keys() if k not in self.feature_columns]

        for col in self.feature_columns:
            if col not in sample:
                missing_fields.append(col)
                continue

            raw_val = sample[col]
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
                missing_fields.append(col)
                continue

            if isinstance(raw_val, bool):
                return False, {
                    "status": "error",
                    "error_type": "INVALID_TYPE",
                    "message": (
                        f"Geçersiz veri tipi: '{col}' alanı sayısal olmalıdır "
                        f"(girilen: {raw_val!r})."
                    ),
                }

            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                return False, {
                    "status": "error",
                    "error_type": "INVALID_TYPE",
                    "message": (
                        f"Geçersiz veri tipi: '{col}' sayısal sensör alanına metin veya "
                        f"dönüştürülemeyen değer girildi (girilen: {raw_val!r})."
                    ),
                }

            if math.isnan(num_val):
                missing_fields.append(col)
                continue

            if math.isinf(num_val):
                return False, {
                    "status": "error",
                    "error_type": "NON_FINITE_VALUE",
                    "message": f"Geçersiz değer: '{col}' sonlu bir sayı olmalıdır (girilen: {raw_val!r}).",
                }

            cleaned_values[col] = num_val

        if missing_fields:
            return False, {
                "status": "error",
                "error_type": "MISSING_SENSOR",
                "message": (
                    f"Eksik sensör bilgisi: {', '.join(missing_fields)} alanları "
                    "boş bırakılamaz veya eksik olamaz."
                ),
            }

        # Fiziksel olarak geçersiz negatif değer kontrolü
        for col in NON_NEGATIVE_SENSORS:
            if col in cleaned_values and cleaned_values[col] < 0:
                return False, {
                    "status": "error",
                    "error_type": "NEGATIVE_VALUE",
                    "message": (
                        f"Geçersiz fiziksel değer: '{col}' negatif olamaz "
                        f"(girilen: {cleaned_values[col]})."
                    ),
                }

        warning_msg: str | None = None
        if all(cleaned_values[col] == 0.0 for col in self.feature_columns):
            warning_msg = (
                "Kontrollü Uyarı: Tüm sensör değerleri sıfır (0) olarak girildi. "
                "Makine kapalı olabilir veya tüm sensörlerde bağlantı/iletim arızası yaşanıyor olabilir."
            )

        return True, {
            "cleaned_values": cleaned_values,
            "ignored_fields": ignored_fields,
            "warning": warning_msg,
        }

    def predict_batch(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Doğrulanmış DataFrame üzerinde toplu yeniden oluşturma ve anomali tahmini yapar.
        Dönen değerler: (reconstructed_scaled, reconstruction_errors, is_anomaly_array)
        """
        X_ordered = X_df[self.feature_columns].astype(np.float64)
        X_scaled = self.scaler.transform(X_ordered)
        X_pred_scaled = self.model.predict(X_scaled, verbose=0)
        errors = np.mean(np.square(X_scaled - X_pred_scaled), axis=1)
        is_anomaly = (errors > self.threshold).astype(int)
        return X_pred_scaled, errors, is_anomaly

    def predict_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Tek bir makine kaydı için kontrollü doğrulama ve anomali tahmini yapar."""
        is_valid, info = self.validate_sample(sample)
        if not is_valid:
            return {
                "status": "error",
                "error_type": info["error_type"],
                "message": info["message"],
                "warning": None,
                "is_anomaly": None,
                "prediction_label": None,
                "reconstruction_error": None,
                "threshold": self.threshold,
                "reconstructed_values": None,
                "used_features": self.feature_columns,
                "ignored_fields": [k for k in sample.keys() if k not in self.feature_columns]
                if isinstance(sample, dict)
                else [],
            }

        cleaned = info["cleaned_values"]
        row_df = pd.DataFrame([cleaned], columns=self.feature_columns)
        X_pred_scaled, errors, is_anomaly_arr = self.predict_batch(row_df)

        err = float(errors[0])
        anomaly_flag = bool(is_anomaly_arr[0] == 1)
        reconstructed_orig = self.scaler.inverse_transform(X_pred_scaled)[0]
        reconstructed_dict = {
            col: round(float(val), 4)
            for col, val in zip(self.feature_columns, reconstructed_orig)
        }

        label = "Anomali" if anomaly_flag else "Normal"
        msg = (
            f"Tahmin: {label} (Yeniden oluşturma hatası: {err:.6f}, "
            f"Eşik değeri: {self.threshold:.6f})"
        )
        if info["warning"]:
            msg = f"{info['warning']} | {msg}"

        return {
            "status": "ok",
            "error_type": None,
            "message": msg,
            "warning": info["warning"],
            "is_anomaly": anomaly_flag,
            "prediction_label": label,
            "reconstruction_error": err,
            "threshold": self.threshold,
            "reconstructed_values": reconstructed_dict,
            "used_features": self.feature_columns,
            "ignored_fields": info["ignored_fields"],
        }


def predict_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Dışarıdan doğrudan tek satırda çağrılabilecek yardımcı fonksiyon."""
    detector = AnomalyDetector()
    return detector.predict_sample(sample)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kaydedilmiş Autoencoder modeli ile endüstriyel anomali tahmini"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help='JSON formatında sensör verisi, örn: \'{"Temperature": 50, "Vibration": 0.6, "Pressure": 3.5, "Motor_RPM": 1400, "Current": 10, "Working_Hours": 8}\'',
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Örnek normal ve anomalili kayıtlarla hızlı tahmin gösterimi yapar.",
    )
    args = parser.parse_args()

    detector = AnomalyDetector()
    print(
        f"Yüklenen model: {detector.best_model_name} | "
        f"Dosya: {detector.model_path.name} | Eşik: {detector.threshold:.6f}"
    )

    if args.json:
        payload = json.loads(args.json)
        result = detector.predict_sample(payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    # Varsayılan veya --demo modu
    demo_samples = {
        "Normal Çalışma Örneği": {
            "Temperature": 49.5,
            "Vibration": 0.72,
            "Pressure": 3.45,
            "Motor_RPM": 1410.0,
            "Current": 9.8,
            "Working_Hours": 10.0,
        },
        "Aşırı Sıcaklık & Yüksek Akım Örneği": {
            "Temperature": 98.0,
            "Vibration": 1.35,
            "Pressure": 4.1,
            "Motor_RPM": 1520.0,
            "Current": 24.5,
            "Working_Hours": 18.0,
        },
    }

    for title, sample in demo_samples.items():
        res = detector.predict_sample(sample)
        print(f"\n--- {title} ---")
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
