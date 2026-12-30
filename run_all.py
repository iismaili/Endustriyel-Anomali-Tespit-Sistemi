"""
Endüstriyel Anomali Tespit Sistemi — Uçtan Uca Çalıştırma Betiği
----------------------------------------------------------------
1. factory_dataset.csv veri setini oluşturur (Bölüm 2 & 3)
2. Ön işleme, 3 Autoencoder modelinin eğitimi, eşik belirleme, değerlendirme,
   grafik üretimi, en iyi modelin kaydedilmesi ve yeniden yükleme doğrulamasını
   gerçekleştirir (Bölüm 4, 5, 6, 7, 8, 10)
3. 8 sistem doğrulama testini çalıştırır (Bölüm 9)
"""

from __future__ import annotations

import json
from pathlib import Path

from src.generate_dataset import create_factory_dataset
from src.system_tests import run_system_verification_tests
from src.train_and_evaluate import run_training_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    create_factory_dataset(PROJECT_ROOT / "factory_dataset.csv")
    summary = run_training_pipeline()
    test_results = run_system_verification_tests()

    with (PROJECT_ROOT / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"training_summary": summary, "system_tests": test_results},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("\nTüm aşamalar başarıyla tamamlandı! Özet: experiment_summary.json")


if __name__ == "__main__":
    main()
