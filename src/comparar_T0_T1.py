"""
comparar_T0_T1.py
==================
Etapa 6 - Análisis comparativo T0 (base) vs T1 (fine-tuneado).

Lee resultados_T0.json y resultados_T1.json (producidos por evaluate.py en
las Etapas 3 y 6 respectivamente) y genera:
  - tabla_comparativa.csv, con columnas Metrica, T0, T1, Diferencia(T1-T0),
    replicando la tabla del Anexo 3 (Ficha de registro de rendimiento
    predictivo) de la tesis: Accuracy, Precision, Recall, F1-score, FPR, FNR.
  - La misma tabla impresa en consola.
  - grafico_comparativo.png: barras agrupadas T0 vs T1 para las 4 métricas
    principales (Accuracy, Precision, Recall, F1-score).

Uso:
    python comparar_T0_T1.py \
        --t0 resultados_T0.json --t1 resultados_T1.json \
        --output_csv tabla_comparativa.csv \
        --output_png grafico_comparativo.png
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Orden y nombres tal como deben aparecer en la tabla del Anexo 3.
METRIC_ROWS = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-score", "f1_score"),
    ("FPR", "fpr"),
    ("FNR", "fnr"),
]

# Las 4 métricas "principales" para el gráfico de barras (FPR/FNR se dejan
# fuera del gráfico porque van en dirección opuesta -bajar es mejor- y
# mezclarlas en la misma escala/lectura que Accuracy/Precision/Recall/F1
# puede confundir la interpretación visual).
CHART_METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Compara resultados_T0.json vs resultados_T1.json (Etapa 6)."
    )
    p.add_argument("--t0", type=str, default="resultados_T0.json")
    p.add_argument("--t1", type=str, default="resultados_T1.json")
    p.add_argument("--output_csv", type=str, default="tabla_comparativa.csv")
    p.add_argument("--output_png", type=str, default="grafico_comparativo.png")
    return p.parse_args()


def load_results(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Corre evaluate.py primero para generarlo."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_table(t0_data, t1_data):
    identities = []
    for data in (t0_data, t1_data):
        try:
            identities.append(data["data_info"]["splits"][data["split_used"]]["samples_sha256"])
        except KeyError as exc:
            raise ValueError("Resultados sin identidad de datos; repite evaluate.py para ambos modelos.") from exc
    if identities[0] != identities[1] or t0_data["n_samples"] != t1_data["n_samples"]:
        raise ValueError("T0 y T1 deben evaluar exactamente las mismas muestras y etiquetas.")
    if t0_data.get("label_names") != t1_data.get("label_names"):
        raise ValueError("Los mapeos de clases son diferentes.")
    rows = []
    for label, key in METRIC_ROWS:
        v0 = float(t0_data[key])
        v1 = float(t1_data[key])
        rows.append(
            {
                "Metrica": label,
                "T0": v0,
                "T1": v1,
                "Diferencia(T1-T0)": v1 - v0,
            }
        )
    return rows


def print_table(rows):
    header = f"{'Metrica':<12} {'T0':>10} {'T1':>10} {'Diferencia(T1-T0)':>20}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['Metrica']:<12} {row['T0']:>10.4f} {row['T1']:>10.4f} "
            f"{row['Diferencia(T1-T0)']:>+20.4f}"
        )


def save_csv(rows, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Metrica", "T0", "T1", "Diferencia(T1-T0)"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_comparison(rows, output_path):
    rows_by_metric = {r["Metrica"]: r for r in rows}
    metrics = [m for m in CHART_METRICS if m in rows_by_metric]
    t0_values = [rows_by_metric[m]["T0"] for m in metrics]
    t1_values = [rows_by_metric[m]["T1"] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars0 = ax.bar(x - width / 2, t0_values, width, label="T0 (base)", color="#7f7f7f")
    bars1 = ax.bar(
        x + width / 2, t1_values, width, label="T1 (fine-tuneado)", color="#2ca02c"
    )

    for bars in (bars0, bars1):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Valor")
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparación T0 vs T1")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()

    t0_data = load_results(args.t0)
    t1_data = load_results(args.t1)

    rows = build_table(t0_data, t1_data)

    print("\n=== Tabla comparativa T0 vs T1 (Anexo 3) ===")
    print_table(rows)

    save_csv(rows, args.output_csv)
    print(f"\n[comparar_T0_T1] Tabla guardada en: {args.output_csv}")

    plot_comparison(rows, args.output_png)
    print(f"[comparar_T0_T1] Gráfico guardado en: {args.output_png}")

    # Nota rápida de interpretación en consola: si T1 mejora Accuracy/F1 y
    # además baja FNR (más importante que FPR en detección de violencia,
    # ya que un falso negativo significa no detectar un evento violento
    # real), eso respalda la hipótesis de que el Fine-Tuning aportó valor.
    acc_row = next(r for r in rows if r["Metrica"] == "Accuracy")
    fnr_row = next(r for r in rows if r["Metrica"] == "FNR")
    print("\n=== Lectura rápida ===")
    print(
        f"Accuracy: {'mejoró' if acc_row['Diferencia(T1-T0)'] > 0 else 'empeoró o igual'} "
        f"({acc_row['Diferencia(T1-T0)']:+.4f})"
    )
    print(
        f"FNR: {'bajó (mejor)' if fnr_row['Diferencia(T1-T0)'] < 0 else 'subió (peor) o igual'} "
        f"({fnr_row['Diferencia(T1-T0)']:+.4f})"
    )


if __name__ == "__main__":
    main()
