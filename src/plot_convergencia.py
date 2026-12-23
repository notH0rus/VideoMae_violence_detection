"""
plot_convergencia.py
=====================
Etapa 5 - Genera la curva de convergencia (train_loss vs val_loss por
época) a partir de historial_entrenamiento.csv, producido por train.py
(Etapa 4).

Corresponde al indicador "estabilidad del proceso de optimización" de la
Ficha de registro de métricas de entrenamiento de la tesis: una curva de
train_loss que sigue bajando mientras val_loss se estanca o sube indica
sobreajuste (overfitting) y sirve como evidencia visual de en qué época el
proceso de optimización dejó de generalizar.

Uso:
    python plot_convergencia.py \
        --history_csv historial_entrenamiento.csv \
        --output curva_convergencia.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(
        description="Grafica train_loss vs val_loss por época a partir del historial de entrenamiento."
    )
    p.add_argument("--history_csv", type=str, required=True,
                   help='Historial explícito de la ejecución que se quiere representar.')
    p.add_argument("--output", type=str, required=True,
                   help='Archivo nuevo para la curva; no sobrescribe registros anteriores.')
    p.add_argument(
        "--title",
        type=str,
        default="Curva de convergencia - Fine-Tuning VideoMAE",
    )
    return p.parse_args()


def load_history(path):
    epochs, train_losses, val_losses = [], [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))
    if not epochs:
        raise ValueError(f"{path} no tiene filas. ¿Se ejecutó train.py correctamente?")
    return epochs, train_losses, val_losses


def plot_convergencia(epochs, train_losses, val_losses, output_path, title):
    best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
    best_epoch = epochs[best_idx]
    best_val_loss = val_losses[best_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", label="Train loss", color="#1f77b4")
    ax.plot(epochs, val_losses, marker="o", label="Val loss", color="#d62728")

    # Marca la época del mejor checkpoint (el que efectivamente guarda train.py).
    ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
    ax.scatter(
        [best_epoch],
        [best_val_loss],
        color="#d62728",
        s=90,
        zorder=5,
        edgecolor="black",
    )
    ax.annotate(
        f"Mejor checkpoint\nepoch={best_epoch}, val_loss={best_val_loss:.4f}",
        xy=(best_epoch, best_val_loss),
        xytext=(10, 15),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
    )

    ax.set_xlabel("Época")
    ax.set_ylabel("Loss (CrossEntropy)")
    ax.set_title(title)
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return best_epoch, best_val_loss


def main():
    args = parse_args()
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(f'La curva ya existe: {output_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.history_csv)
    if not history_path.exists():
        raise FileNotFoundError(
            f"No se encontró {history_path}. Corre train.py primero (Etapa 4/5)."
        )

    epochs, train_losses, val_losses = load_history(history_path)
    best_epoch, best_val_loss = plot_convergencia(
        epochs, train_losses, val_losses, args.output, args.title
    )

    print(f"[plot_convergencia] Curva guardada en: {args.output}")
    print(
        f"[plot_convergencia] Mejor época según val_loss: {best_epoch} "
        f"(val_loss={best_val_loss:.4f}) -> debe coincidir con el checkpoint "
        f"guardado en la carpeta de checkpoints de esa misma ejecución"
    )

    # Nota de diagnóstico simple para dejar constancia en consola/logs.
    if train_losses[-1] < train_losses[0] and val_losses[-1] > best_val_loss:
        print(
            "[plot_convergencia] Diagnóstico: train_loss sigue bajando mientras "
            "val_loss ya subió respecto de su mínimo -> señal de sobreajuste "
            "(overfitting) después de la época "
            f"{best_epoch}."
        )


if __name__ == "__main__":
    main()
