"""
Bölüm 4, 5, 6, 7, 8 ve 10: Ön İşleme, Autoencoder Mimarisi, Kayıp Fonksiyonu
Deneyleri, Anomali Tespiti, Performans Analizi, Görselleştirme ve Model Kaydetme
--------------------------------------------------------------------------------
PDF'deki tüm teknik gereksinimlere tam uyumlu şekilde:
  - Yalnızca 6 sensör özelliğini kullanır; kapsam dışı sütunların dışlanma
    nedenlerini raporlar.
  - Normal kayıtları %70 eğitim (1.050), %10 doğrulama (150), %20 test (300)
    olarak böler; 150 anomali kaydını yalnızca test kümesine (toplam 450) ekler.
  - StandardScaler'ı yalnızca eğitim kümesine fit eder (veri sızıntısını önler).
  - Exact 6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6 Autoencoder kurar,
    toplam 6.217 parametreyi matematiksel olarak hesaplar ve model.summary()
    çıktısıyla doğrular.
  - Aynı mimari ve BİREBİR AYNI başlangıç ağırlıkları ile 3 bağımsız model
    (Model A: MSE, Model B: MAE, Model C: Huber delta=1.0) eğitir.
  - Ortak yeniden oluşturma hatası (örnek başına MSE) ile her model için
    doğrulama kümesinin 95. yüzdelik değerini eşik olarak belirler.
  - Accuracy, Precision, Recall, F1-Score, MSE, MAE, eğitim süresi, eşik değeri
    ve Confusion Matrix hesaplayıp results.csv ve plots/*.png üretir.
  - Doğrulama kümesindeki ortak yeniden oluşturma hatasına göre en başarılı
    modeli anomaly_model.keras, scaler.pkl ve config.json olarak kaydeder.
  - Kaydetme öncesi ve yeniden yükleme sonrası tahminlerin birebir eşleştiğini
    doğrular.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "42")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RANDOM_SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0
THRESHOLD_PERCENTILE = 95

FEATURE_COLUMNS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

EXCLUDED_COLUMNS_EXPLANATION = {
    "Record_ID": "Her satıra özgü benzersiz kimlik numarasıdır; makinenin fiziksel çalışma durumunu temsil etmez, modele dahil edilirse ezberlemeye (overfitting) yol açar.",
    "Machine_ID": "Kategorik makine etiketidir; modelin makine kimliğine değil tüm makineler için ortak fiziksel sensör davranışına genelleme yapması hedeflenir.",
    "Is_Anomaly": "Hedef/değerlendirme etiketidir (ground truth); Autoencoder yalnızca normal verilerle denetimsiz (unsupervised) eğitildiği için girdi olarak kullanılmaz, yalnızca test değerlendirmesinde kullanılır.",
    "Maintenance_Note": "Serbest metin bakım kayıtlarıdır; güncel proje kapsamında modelin yalnızca sayısal sensör özelliklerinden öğrenmesi istenmektedir.",
    "Archived_Task": "Önceki ilgisiz projelere (NLP, personel takip, satış tahmini, yemek menüsü) ve eski sınıflandırma yapılandırmasına (A-105) ait kapsam dışı arşiv notlarıdır; modele kesinlikle dahil edilmemelidir.",
}


class IterationCounter(keras.callbacks.Callback):
    """Eğitim sırasındaki gerçek batch/iterasyon sayısını doğrular."""

    def __init__(self) -> None:
        super().__init__()
        self.total_iterations = 0

    def on_train_batch_end(self, batch: int, logs: dict[str, Any] | None = None) -> None:
        self.total_iterations += 1


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def build_autoencoder(input_dim: int = 6, name: str = "Industrial_Autoencoder") -> keras.Model:
    """
    Bölüm 5 mimarisi:
      Encoder : Input(6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu) -> Bottleneck(3, relu)
      Decoder : Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Output(6, linear)
    """
    inputs = keras.Input(shape=(input_dim,), name="sensor_input")

    # Encoder
    x = layers.Dense(64, activation="relu", name="encoder_dense_64")(inputs)
    x = layers.Dense(32, activation="relu", name="encoder_dense_32")(x)
    x = layers.Dense(16, activation="relu", name="encoder_dense_16")(x)
    bottleneck = layers.Dense(3, activation="relu", name="bottleneck_3")(x)

    # Decoder
    x = layers.Dense(16, activation="relu", name="decoder_dense_16")(bottleneck)
    x = layers.Dense(32, activation="relu", name="decoder_dense_32")(x)
    x = layers.Dense(64, activation="relu", name="decoder_dense_64")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction_output")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def compute_and_verify_parameters(model: keras.Model) -> dict[str, Any]:
    """Modelin toplam parametre sayısını katman bazında matematiksel hesaplar ve doğrular."""
    layer_dims = [
        ("encoder_dense_64", 6, 64),
        ("encoder_dense_32", 64, 32),
        ("encoder_dense_16", 32, 16),
        ("bottleneck_3", 16, 3),
        ("decoder_dense_16", 3, 16),
        ("decoder_dense_32", 16, 32),
        ("decoder_dense_64", 32, 64),
        ("reconstruction_output", 64, 6),
    ]

    breakdown = []
    manual_total = 0
    for layer_name, in_u, out_u in layer_dims:
        weights_count = in_u * out_u
        bias_count = out_u
        total_layer = weights_count + bias_count
        manual_total += total_layer
        breakdown.append(
            {
                "layer": layer_name,
                "in_units": in_u,
                "out_units": out_u,
                "formula": f"({in_u} x {out_u}) + {out_u}",
                "params": total_layer,
            }
        )

    keras_total = int(model.count_params())
    assert manual_total == keras_total, (
        f"Parametre uyumsuzluğu! Matematiksel: {manual_total}, Keras: {keras_total}"
    )

    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    summary_text = buf.getvalue()

    print("\n" + "=" * 72)
    print("BÖLÜM 5: AUTOENCODER MİMARİSİ VE PARAMETRE DOĞRULAMA")
    print("=" * 72)
    for item in breakdown:
        print(f"  {item['layer']:24s}: {item['formula']:15s} = {item['params']:5d}")
    print("-" * 72)
    print(f"  Matematiksel Toplam Parametre : {manual_total:,}")
    print(f"  model.count_params() Çıktısı  : {keras_total:,}")
    print("  Doğrulama Durumu              : BAŞARILI (Birebir Eşleşti)")
    print("\nmodel.summary() Çıktısı:")
    print(summary_text)

    return {
        "breakdown": breakdown,
        "manual_total": manual_total,
        "keras_total": keras_total,
        "summary_text": summary_text,
    }


def common_reconstruction_error(x_true: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    """Tüm modeller için ortak yeniden oluşturma hatası: örnek başına MSE."""
    return np.mean(np.square(x_true - x_pred), axis=1)


def generate_plots(
    plots_dir: Path,
    df: pd.DataFrame,
    histories: dict[str, dict[str, list[float]]],
    error_store: dict[str, dict[str, np.ndarray]],
    thresholds: dict[str, float],
    cm_store: dict[str, np.ndarray],
    results_df: pd.DataFrame,
) -> list[str]:
    """Proje raporu için tüm grafikleri yüksek çözünürlükte kaydeder."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    saved_files: list[str] = []

    # 1. Eğitim ve Doğrulama Kayıp Eğrileri
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"Model A (MSE)": "#1f77b4", "Model B (MAE)": "#ff7f0e", "Model C (Huber)": "#2ca02c"}
    epochs_axis = range(1, EPOCHS + 1)

    for ax, (model_label, hist) in zip(axes, histories.items()):
        c = colors[model_label]
        ax.plot(epochs_axis, hist["loss"], marker="o", markersize=4, linewidth=2, color=c, label="Eğitim Kaybı")
        ax.plot(
            epochs_axis,
            hist["val_loss"],
            marker="s",
            markersize=4,
            linewidth=2,
            linestyle="--",
            color="#d62728",
            label="Doğrulama Kaybı",
        )
        ax.set_title(f"{model_label}\nEğitim & Doğrulama Kaybı", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Kayıp Değeri")
        ax.set_xticks(range(0, EPOCHS + 1, 2))
        ax.legend(frameon=True)
        ax.grid(True, alpha=0.35)

    plt.tight_layout()
    p1 = plots_dir / "training_validation_losses.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Yeniden Oluşturma Hatası Dağılımları ve 95. Yüzdelik Eşik Çizgisi
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for ax, (model_label, errs) in zip(axes, error_store.items()):
        thr = thresholds[model_label]
        test_norm = errs["test_normal"]
        test_anom = errs["test_anomaly"]
        val_norm = errs["val"]

        # Log10 ölçeği anomali kuyruğunu ve normal dağılımı aynı eksende net gösterir
        eps = 1e-6
        ax.hist(
            np.log10(val_norm + eps),
            bins=25,
            alpha=0.45,
            color="#17becf",
            label="Doğrulama (Normal)",
            density=True,
        )
        ax.hist(
            np.log10(test_norm + eps),
            bins=30,
            alpha=0.55,
            color="#1f77b4",
            label="Test (Normal)",
            density=True,
        )
        ax.hist(
            np.log10(test_anom + eps),
            bins=30,
            alpha=0.65,
            color="#d62728",
            label="Test (Anomali)",
            density=True,
        )
        ax.axvline(
            np.log10(thr + eps),
            color="black",
            linestyle="--",
            linewidth=2,
            label=f"P95 Eşik ({thr:.4f})",
        )
        ax.set_title(f"{model_label}\nYeniden Oluşturma Hatası (log10 MSE)", fontweight="bold")
        ax.set_xlabel("log10(Yeniden Oluşturma Hatası)")
        ax.set_ylabel("Yoğunluk")
        ax.legend(fontsize=8.5, frameon=True)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p2 = plots_dir / "reconstruction_error_distributions.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (model_label, cm) in zip(axes, cm_store.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
            xticklabels=["Normal (0)", "Anomali (1)"],
            yticklabels=["Normal (0)", "Anomali (1)"],
        )
        ax.set_title(f"{model_label}\nConfusion Matrix", fontweight="bold")
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    p3 = plots_dir / "confusion_matrices.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. Model Karşılaştırma Grafiği (Sınıflandırma Metrikleri + Doğrulama Hataları)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))

    metrics_cols = ["Accuracy", "Precision", "Recall", "F1_Score"]
    x = np.arange(len(metrics_cols))
    width = 0.25
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for idx, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics_cols]
        bars = ax1.bar(
            x + (idx - 1) * width,
            vals,
            width,
            label=f"{row['Model']} ({row['Loss_Function']})",
            color=palette[idx],
        )
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"])
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Skor")
    ax1.set_title("Anomali Tespit Performansı Karşılaştırması", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, axis="y", alpha=0.35)

    # Sağ panel: Ortak Doğrulama MSE ve MAE karşılaştırması
    x2 = np.arange(len(results_df))
    w2 = 0.34
    bars_mse = ax2.bar(
        x2 - w2 / 2, results_df["Val_MSE"], w2, label="Doğrulama MSE (Ortak Hata)", color="#3b528b"
    )
    bars_mae = ax2.bar(
        x2 + w2 / 2, results_df["Val_MAE"], w2, label="Doğrulama MAE", color="#21918c"
    )
    for bar in list(bars_mse) + list(bars_mae):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(results_df["Val_MAE"].max(), results_df["Val_MSE"].max()) * 0.02,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [f"{r['Model']}\n({r['Loss_Function']})" for _, r in results_df.iterrows()]
    )
    ax2.set_ylabel("Hata Değeri (Ölçeklenmiş Uzay)")
    ax2.set_title("Doğrulama Kümesi Yeniden Oluşturma Hataları", fontweight="bold")
    ax2.legend(frameon=True)
    ax2.grid(True, axis="y", alpha=0.35)

    plt.tight_layout()
    p4 = plots_dir / "model_comparison.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. Sensör Dağılımları (Normal vs Anomali)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes_flat = axes.flatten()
    normal_df = df[df["Is_Anomaly"] == 0]
    anomaly_df = df[df["Is_Anomaly"] == 1]

    for ax, col in zip(axes_flat, FEATURE_COLUMNS):
        ax.hist(normal_df[col], bins=30, alpha=0.65, color="#1f77b4", label="Normal (n=1500)", density=True)
        ax.hist(anomaly_df[col], bins=25, alpha=0.65, color="#d62728", label="Anomali (n=150)", density=True)
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Yoğunluk")
        ax.legend(fontsize=8.5)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Endüstriyel Sensör Özelliklerinin Normal ve Anomali Dağılımları", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p5 = plots_dir / "sensor_distributions.png"
    fig.savefig(p5, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p5.name)

    return saved_files


def run_training_pipeline() -> dict[str, Any]:
    set_global_seeds(RANDOM_SEED)

    dataset_path = PROJECT_ROOT / "factory_dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {dataset_path}. Önce src/generate_dataset.py çalıştırılmalıdır."
        )

    df = pd.read_csv(dataset_path)

    # ------------------------------------------------------------------
    # BÖLÜM 4: VERİ ÖN İŞLEME
    # ------------------------------------------------------------------
    print("=" * 72)
    print("BÖLÜM 4: VERİ ÖN İŞLEME")
    print("=" * 72)
    print(f"Modelde kullanılan sensör sütunları ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")
    print("\nModel dışında bırakılan sütunlar ve gerekçeleri:")
    for col, reason in EXCLUDED_COLUMNS_EXPLANATION.items():
        print(f"  - {col:18s}: {reason}")

    df_normal = df[df["Is_Anomaly"] == 0].copy()
    df_anomaly = df[df["Is_Anomaly"] == 1].copy()

    # Normal kayıtları %70 eğitim (1050), %10 doğrulama (150), %20 test (300) olarak böl
    normal_train, normal_temp = train_test_split(
        df_normal, test_size=0.30, random_state=RANDOM_SEED, shuffle=True
    )
    normal_val, normal_test = train_test_split(
        normal_temp, test_size=(2.0 / 3.0), random_state=RANDOM_SEED, shuffle=True
    )

    assert len(normal_train) == 1050
    assert len(normal_val) == 150
    assert len(normal_test) == 300
    assert len(df_anomaly) == 150

    # Test kümesi = %20 normal (300) + tüm anomaliler (150) = 450 kayıt
    df_test = pd.concat([normal_test, df_anomaly], ignore_index=True)

    X_train_raw = normal_train[FEATURE_COLUMNS].astype(np.float64)
    X_val_raw = normal_val[FEATURE_COLUMNS].astype(np.float64)
    X_test_raw = df_test[FEATURE_COLUMNS].astype(np.float64)
    y_test = df_test["Is_Anomaly"].to_numpy(dtype=int)

    # Ölçeklendirme YALNIZCA eğitim verisine fit edilir
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Autoencoder için girdi ve hedef dizileri aynıdır (X -> X)
    y_train_target = X_train_scaled.copy()
    y_val_target = X_val_scaled.copy()

    print("\nVeri Bölünmesi ve Dizi Boyutları:")
    print(f"  Eğitim (Normal %70) Girdi Boyutu    : {X_train_scaled.shape}")
    print(f"  Eğitim (Normal %70) Hedef Boyutu    : {y_train_target.shape}")
    print(f"  Doğrulama (Normal %10) Girdi Boyutu : {X_val_scaled.shape}")
    print(f"  Doğrulama (Normal %10) Hedef Boyutu : {y_val_target.shape}")
    print(
        f"  Test (Normal %20 + Anomali) Boyutu  : {X_test_scaled.shape} "
        f"(Normal: {(y_test == 0).sum()}, Anomali: {(y_test == 1).sum()})"
    )

    # ------------------------------------------------------------------
    # BÖLÜM 5: AUTOENCODER MİMARİSİ VE PARAMETRE DOĞRULAMASI
    # ------------------------------------------------------------------
    set_global_seeds(RANDOM_SEED)
    template_model = build_autoencoder(input_dim=len(FEATURE_COLUMNS), name="Autoencoder_Template")
    initial_weights = [w.copy() for w in template_model.get_weights()]
    param_info = compute_and_verify_parameters(template_model)

    # ------------------------------------------------------------------
    # BÖLÜM 6, 7 & 8: KAYIP FONKSİYONU DENEYLERİ, EŞİK VE PERFORMANS
    # ------------------------------------------------------------------
    print("=" * 72)
    print("BÖLÜM 6, 7 & 8: KAYIP FONKSİYONU DENEYLERİ VE PERFORMANS ANALİZİ")
    print("=" * 72)
    print(
        f"Ortak Hiperparametreler -> Optimizer: Adam | LR: {LEARNING_RATE} | "
        f"Epoch: {EPOCHS} | Batch Size: {BATCH_SIZE} | Huber Delta: {HUBER_DELTA}"
    )

    experiments = [
        {
            "key": "Model A",
            "label": "Model A (MSE)",
            "loss_name": "MSE",
            "loss_fn": keras.losses.MeanSquaredError(),
            "huber_delta": None,
        },
        {
            "key": "Model B",
            "label": "Model B (MAE)",
            "loss_name": "MAE",
            "loss_fn": keras.losses.MeanAbsoluteError(),
            "huber_delta": None,
        },
        {
            "key": "Model C",
            "label": "Model C (Huber)",
            "loss_name": f"Huber (delta={HUBER_DELTA})",
            "loss_fn": keras.losses.Huber(delta=HUBER_DELTA),
            "huber_delta": HUBER_DELTA,
        },
    ]

    trained_models: dict[str, keras.Model] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    error_store: dict[str, dict[str, np.ndarray]] = {}
    thresholds: dict[str, float] = {}
    cm_store: dict[str, np.ndarray] = {}
    results_rows: list[dict[str, Any]] = []
    total_iterations_all_models = 0
    iterations_per_model_map: dict[str, int] = {}

    for exp in experiments:
        # Her model aynı başlangıç ağırlıkları ve aynı batch sırası ile başlar
        set_global_seeds(RANDOM_SEED)
        model = build_autoencoder(
            input_dim=len(FEATURE_COLUMNS),
            name=exp["key"].replace(" ", "_") + "_" + exp["loss_name"].split()[0],
        )
        model.set_weights([w.copy() for w in initial_weights])

        # Birebir aynı başlangıç ağırlığı doğrulaması
        for w_init, w_curr in zip(initial_weights, model.get_weights()):
            assert np.array_equal(w_init, w_curr), "Başlangıç ağırlıkları eşleşmiyor!"

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss=exp["loss_fn"],
        )

        iter_counter = IterationCounter()
        t0 = time.perf_counter()
        history = model.fit(
            X_train_scaled,
            y_train_target,
            validation_data=(X_val_scaled, y_val_target),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=0,
            callbacks=[iter_counter],
        )
        train_time_sec = time.perf_counter() - t0

        expected_steps_per_epoch = math.ceil(len(X_train_scaled) / BATCH_SIZE)
        expected_iters = expected_steps_per_epoch * EPOCHS
        assert iter_counter.total_iterations == expected_iters, (
            f"Beklenen iterasyon {expected_iters}, ölçülen {iter_counter.total_iterations}"
        )
        iterations_per_model_map[exp["key"]] = iter_counter.total_iterations
        total_iterations_all_models += iter_counter.total_iterations

        # Bölüm 7: Doğrulama verilerinde ortak yöntemle (MSE) yeniden oluşturma hatası
        val_pred = model.predict(X_val_scaled, verbose=0)
        val_errors = common_reconstruction_error(X_val_scaled, val_pred)
        val_mse = float(np.mean(val_errors))
        val_mae = float(np.mean(np.abs(X_val_scaled - val_pred)))

        # 95. yüzdelik değerine göre model bazlı eşik (test verisi kesinlikle kullanılmaz)
        threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))

        # Test verisinde anomali tespiti
        test_pred = model.predict(X_test_scaled, verbose=0)
        test_errors = common_reconstruction_error(X_test_scaled, test_pred)
        y_pred = (test_errors > threshold).astype(int)

        # Test normal alt kümesinde yeniden oluşturma kalitesi
        test_norm_mask = y_test == 0
        test_anom_mask = y_test == 1
        test_normal_mse = float(np.mean(test_errors[test_norm_mask]))
        test_normal_mae = float(
            np.mean(np.abs(X_test_scaled[test_norm_mask] - test_pred[test_norm_mask]))
        )
        test_anomaly_mse = float(np.mean(test_errors[test_anom_mask]))

        # Bölüm 8: Sınıflandırma metrikleri ve Confusion Matrix
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        final_train_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])

        trained_models[exp["key"]] = model
        histories[exp["label"]] = {
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        }
        error_store[exp["label"]] = {
            "val": val_errors,
            "test_normal": test_errors[test_norm_mask],
            "test_anomaly": test_errors[test_anom_mask],
        }
        thresholds[exp["label"]] = threshold
        cm_store[exp["label"]] = cm

        row = {
            "Model": exp["key"],
            "Loss_Function": exp["loss_name"],
            "Huber_Delta": exp["huber_delta"] if exp["huber_delta"] is not None else "-",
            "Accuracy": round(acc, 6),
            "Precision": round(prec, 6),
            "Recall": round(rec, 6),
            "F1_Score": round(f1, 6),
            "MSE": round(val_mse, 6),
            "MAE": round(val_mae, 6),
            "Val_MSE": round(val_mse, 6),
            "Val_MAE": round(val_mae, 6),
            "Test_Normal_MSE": round(test_normal_mse, 6),
            "Test_Normal_MAE": round(test_normal_mae, 6),
            "Test_Anomaly_MSE": round(test_anomaly_mse, 6),
            "Final_Train_Loss": round(final_train_loss, 6),
            "Final_Val_Loss": round(final_val_loss, 6),
            "Training_Time_Sec": round(train_time_sec, 4),
            "Anomaly_Threshold_P95": round(threshold, 6),
            "Iterations": iter_counter.total_iterations,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        }
        results_rows.append(row)

        print(f"\n[{exp['label']}]")
        print(
            f"  Eğitim Süresi: {train_time_sec:.3f} sn | İterasyon: {iter_counter.total_iterations} "
            f"| Son Train Loss: {final_train_loss:.6f} | Son Val Loss: {final_val_loss:.6f}"
        )
        print(
            f"  Ortak Val MSE: {val_mse:.6f} | Val MAE: {val_mae:.6f} | "
            f"P95 Eşik: {threshold:.6f}"
        )
        print(
            f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1-Score: {f1:.4f}"
        )
        print(f"  Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    results_df = pd.DataFrame(results_rows)
    results_csv_path = PROJECT_ROOT / "results.csv"
    results_df.to_csv(results_csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "-" * 72)
    print("KARŞILAŞTIRMA TABLOSU (results.csv kaydedildi):")
    print(
        results_df[
            [
                "Model",
                "Loss_Function",
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "Val_MSE",
                "Val_MAE",
                "Training_Time_Sec",
                "Anomaly_Threshold_P95",
            ]
        ].to_string(index=False)
    )
    print(f"\nÜç modelin toplam iterasyon sayısı: {total_iterations_all_models} (Model başına {expected_iters})")

    # ------------------------------------------------------------------
    # GRAFİKLERİ OLUŞTUR
    # ------------------------------------------------------------------
    saved_plots = generate_plots(
        plots_dir=PROJECT_ROOT / "plots",
        df=df,
        histories=histories,
        error_store=error_store,
        thresholds=thresholds,
        cm_store=cm_store,
        results_df=results_df,
    )
    print(f"\nKaydedilen grafikler (plots/): {saved_plots}")

    # ------------------------------------------------------------------
    # BÖLÜM 10: EN BAŞARILI MODELİ SEÇME, KAYDETME VE YENİDEN YÜKLEME DOĞRULAMASI
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("BÖLÜM 10: MODEL KAYDETME VE YENİDEN YÜKLEME DOĞRULAMASI")
    print("=" * 72)

    # Doğrulama kümesindeki ortak yeniden oluşturma hatasına (Val_MSE) göre en düşük hatalı model
    best_idx = int(results_df["Val_MSE"].idxmin())
    best_row = results_df.iloc[best_idx]
    best_model_key = str(best_row["Model"])
    best_model = trained_models[best_model_key]
    best_threshold = float(best_row["Anomaly_Threshold_P95"])

    # Kaydetme öncesi test tahminleri
    pred_before_scaled = best_model.predict(X_test_scaled, verbose=0)
    errors_before = common_reconstruction_error(X_test_scaled, pred_before_scaled)
    flags_before = (errors_before > best_threshold).astype(int)

    model_path = PROJECT_ROOT / "anomaly_model.keras"
    scaler_path = PROJECT_ROOT / "scaler.pkl"
    config_path = PROJECT_ROOT / "config.json"

    best_model.save(model_path)
    joblib.dump(scaler, scaler_path)

    config_payload = {
        "best_model_name": best_model_key,
        "loss_function": str(best_row["Loss_Function"]),
        "selection_criterion": "Doğrulama kümesindeki en düşük ortak yeniden oluşturma hatası (Val_MSE)",
        "common_error_metric": "mean_squared_error_per_sample",
        "val_mean_reconstruction_error": float(best_row["Val_MSE"]),
        "val_mae": float(best_row["Val_MAE"]),
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": best_threshold,
        "huber_delta_experiment": HUBER_DELTA,
        "feature_columns": FEATURE_COLUMNS,
        "model_path": "anomaly_model.keras",
        "scaler_path": "scaler.pkl",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "random_seed": RANDOM_SEED,
        "iterations_per_model": iterations_per_model_map[best_model_key],
        "total_iterations_all_models": total_iterations_all_models,
        "total_trainable_parameters": param_info["keras_total"],
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, ensure_ascii=False, indent=2)

    print(f"Seçilen en başarılı model : {best_model_key} ({best_row['Loss_Function']})")
    print(f"Ortak Doğrulama MSE       : {best_row['Val_MSE']:.6f}")
    print(f"Anomali Eşik Değeri (P95) : {best_threshold:.6f}")
    print(f"Kaydedilen dosyalar       : {model_path.name}, {scaler_path.name}, {config_path.name}")

    # predict.py üzerinden yeniden yükleme ve eğitim tekrarlamadan tahmin doğrulaması
    from predict import AnomalyDetector

    reloaded_detector = AnomalyDetector(
        model_path=model_path,
        scaler_path=scaler_path,
        config_path=config_path,
    )
    pred_after_scaled, errors_after, flags_after = reloaded_detector.predict_batch(X_test_raw)

    max_pred_diff = float(np.max(np.abs(pred_before_scaled - pred_after_scaled)))
    max_err_diff = float(np.max(np.abs(errors_before - errors_after)))
    flags_exact_match = bool(np.array_equal(flags_before, flags_after))

    assert np.allclose(pred_before_scaled, pred_after_scaled, atol=1e-6), (
        f"Yeniden yükleme sonrası tahmin sapması çok büyük: {max_pred_diff}"
    )
    assert flags_exact_match, "Kaydetme öncesi ve sonrası anomali kararları eşleşmiyor!"

    print("\nYeniden Yükleme Doğrulama Sonuçları:")
    print(f"  Maksimum Çıktı Farkı (|y_önce - y_sonra|) : {max_pred_diff:.10f}")
    print(f"  Maksimum Hata Farkı  (|e_önce - e_sonra|) : {max_err_diff:.10f}")
    print(f"  İkili Anomali Kararları Birebir Eşleşme   : {flags_exact_match} ({len(flags_after)}/{len(flags_after)})")

    # Raporlama için tam özet JSON'u (scratch / dahili referans değil, temiz özet)
    summary = {
        "parameters": {
            "manual_total": param_info["manual_total"],
            "keras_total": param_info["keras_total"],
            "breakdown": param_info["breakdown"],
        },
        "splits": {
            "train_normal": int(len(X_train_scaled)),
            "val_normal": int(len(X_val_scaled)),
            "test_normal": int((y_test == 0).sum()),
            "test_anomaly": int((y_test == 1).sum()),
            "test_total": int(len(X_test_scaled)),
        },
        "iterations": {
            "steps_per_epoch": int(math.ceil(len(X_train_scaled) / BATCH_SIZE)),
            "epochs": EPOCHS,
            "per_model": iterations_per_model_map,
            "total_all_models": total_iterations_all_models,
        },
        "results": results_rows,
        "best_model": {
            "name": best_model_key,
            "loss_function": str(best_row["Loss_Function"]),
            "val_mse": float(best_row["Val_MSE"]),
            "threshold": best_threshold,
        },
        "reload_verification": {
            "max_prediction_abs_diff": max_pred_diff,
            "max_error_abs_diff": max_err_diff,
            "exact_decision_match": flags_exact_match,
            "tested_samples": int(len(flags_after)),
        },
        "saved_plots": saved_plots,
    }
    return summary


if __name__ == "__main__":
    run_training_pipeline()
