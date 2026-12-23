"""
evaluate.py
===========
Etapa 3 (y reutilizable en Etapa 6) - Evaluación de VideoMAEForVideoClassification
sobre el set de test del manifiesto de la Etapa 1.

Uso:
    python evaluate.py \
        --model_path MCG-NJU/videomae-base-finetuned-kinetics \
        --manifest_path dataset_manifest.csv \
        --batch_size 4 \
        --output_prefix T0

Para T0 (Etapa 3): --model_path apunta al checkpoint preentrenado de
HuggingFace (por defecto "MCG-NJU/videomae-base-finetuned-kinetics"). Como
ese modelo tiene 400 clases de Kinetics, se recrea la cabeza de clasificación
con num_labels=2 e ignore_mismatched_sizes=True. Esa cabeza nueva se
inicializa aleatoriamente (transformers reemplaza la capa "classifier" con
pesos random cuando el tamaño no coincide), por lo que T0 mide únicamente la
calidad de las representaciones preentrenadas combinadas con una cabeza SIN
entrenar. Es la referencia mínima antes del Fine-Tuning.

Para T1 en la Etapa 6: --model_path apuntará a la carpeta del checkpoint ya
fine-tuneado (guardado con `model.save_pretrained(...)`), que ya trae su
propia cabeza de 2 clases entrenada, así que ignore_mismatched_sizes=True no
tiene efecto en ese caso (los tamaños ya coinciden).

Entregables que produce este script (con --output_prefix T0 o T1):
    resultados_<prefix>.json
    matriz_confusion_<prefix>.png
"""

import argparse
import json
import csv
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin display, para correr en servidor/headless
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import VideoMAEForVideoClassification

from video_dataset import ViolenceVideoDataset, collate_skip_none

from experiment_utils import file_sha256, inspect_manifest, environment_info, write_json
from transformers import VideoMAEImageProcessor

LABEL_NAMES = ["non_violence", "violence"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Evalúa un modelo VideoMAEForVideoClassification sobre el split de test."
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="MCG-NJU/videomae-base-finetuned-kinetics",
        help=(
            "Ruta a evaluar. Acepta 3 formas: (1) id de HuggingFace del "
            "modelo preentrenado, para T0; (2) carpeta en formato HF "
            "(guardada con save_pretrained, p.ej. checkpoints/best_model_hf), "
            "para T1; (3) archivo .pt/.pth crudo guardado por train.py "
            "(p.ej. checkpoints/best_model.pt) — en este caso se reconstruye "
            "la arquitectura desde --base_model_name y se le carga el "
            "state_dict del checkpoint."
        ),
    )
    p.add_argument(
        "--base_model_name",
        type=str,
        default="MCG-NJU/videomae-base-finetuned-kinetics",
        help=(
            "Checkpoint de HuggingFace usado para reconstruir la "
            "arquitectura cuando --model_path es un archivo .pt/.pth crudo "
            "(debe ser el mismo --model_name usado en train.py). Ignorado "
            "si --model_path ya es un id de HF o una carpeta en formato HF."
        ),
    )
    p.add_argument(
        "--manifest_path",
        type=str,
        default="dataset_manifest_rwf_clean.csv",
        help="Ruta al manifiesto CSV de la Etapa 1.",
    )
    p.add_argument(
        "--split",
        type=str,
        default="val",
        help=(
            "Valor de la columna 'split' del manifiesto a usar como set de "
            "evaluación (por defecto 'val', validación interna). Si el manifiesto de la "
            "Etapa 1 solo tiene 'train'/'val' y todavía no separaste un "
            "split de test dedicado: en ese caso pasa --split val."
        ),
    )
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--output_prefix",
        type=str,
        default="T0",
        help="Prefijo para los archivos de salida (T0, T1, ...).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Carpeta donde guardar resultados_<prefix>.json y matriz_confusion_<prefix>.png.",
    )
    p.add_argument(
        "--error_log_path",
        type=str,
        default="dataset_errors.log",
        help="Log de videos que fallan al cargarse; por defecto se detiene la evaluación.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument('--processor_path', default=None)
    p.add_argument('--base_model_revision', default=None)
    p.add_argument('--freeze_path', default=None, help='Cierre externo que debe verificarse antes y después de inferencia.')
    return p.parse_args()


def build_model(model_path, base_model_name, num_labels=2, revision=None):
    """
    Carga VideoMAEForVideoClassification adaptando la cabeza de clasificación
    a `num_labels` clases.

    Soporta dos casos:
    - model_path es un id de HuggingFace o una carpeta en formato HF
      (config.json + pesos, p.ej. guardada con save_pretrained): se carga
      directo con from_pretrained. ignore_mismatched_sizes=True permite que
      esto funcione tanto si la cabeza original no coincide en tamaño (T0,
      400 clases de Kinetics -> se reinicializa al azar con 2 clases) como
      si ya coincide (T1, el checkpoint HF ya tiene su propia cabeza de 2
      clases entrenada, y en ese caso ignore_mismatched_sizes simplemente no
      tiene efecto).
    - model_path es un archivo .pt/.pth: es un checkpoint "crudo" guardado
      por train.py (state_dict + optimizer_state + metadata, NO un
      directorio de HuggingFace). En ese caso se reconstruye la arquitectura
      desde `base_model_name` (mismo --model_name usado en train.py) con la
      cabeza ya en tamaño num_labels, y se le carga encima el
      'model_state_dict' del checkpoint (que ya trae la cabeza fine-tuneada,
      así que sobreescribe la inicialización aleatoria).
    """
    id2label = {i: name for i, name in enumerate(LABEL_NAMES)}
    label2id = {name: i for i, name in enumerate(LABEL_NAMES)}

    is_raw_checkpoint = Path(model_path).suffix.lower() in (".pt", ".pth")

    if is_raw_checkpoint:
        print(
            f"[evaluate] '{model_path}' es un checkpoint crudo (.pt) -> "
            f"reconstruyendo arquitectura desde base_model_name='{base_model_name}' "
            "y cargando el state_dict encima."
        )
        model = VideoMAEForVideoClassification.from_pretrained(
            base_model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
            revision=revision,
        )
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        if missing or unexpected:
            # Con strict=True esto no debería poder pasar, pero se deja
            # como salvaguarda explícita en vez de fallar silenciosamente.
            raise RuntimeError(
                f"Mismatch al cargar state_dict: missing={missing}, unexpected={unexpected}"
            )
        epoch = checkpoint.get("epoch")
        val_loss = checkpoint.get("val_loss")
        freeze_info = checkpoint.get("freeze_info")
        print(
            f"[evaluate] Checkpoint cargado: epoch={epoch} | val_loss={val_loss} | "
            f"freeze_info={freeze_info}"
        )
        return model, {
            "loaded_from": "raw_checkpoint",
            "run_id": checkpoint.get("run_id"),
            "training_args": checkpoint.get("args"),
            "training_data_info": checkpoint.get("data_info"),
            "checkpoint_sha256": file_sha256(model_path),
            "checkpoint_epoch": epoch,
            "checkpoint_val_loss": val_loss,
            "checkpoint_freeze_info": freeze_info,
            "base_model_name": base_model_name,
        }
    else:
        model = VideoMAEForVideoClassification.from_pretrained(
            model_path,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
            revision=revision,
        )
        return model, {"loaded_from": "from_pretrained", "model_path": str(model_path)}


@torch.no_grad()
def run_inference(model, dataloader, device, use_amp):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []  # probabilidad de la clase "violence" (útil para análisis futuro)

    for pixel_values, labels in dataloader:
        pixel_values = pixel_values.to(device, non_blocking=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(pixel_values=pixel_values)
                logits = outputs.logits
        else:
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits

        probs = torch.softmax(logits.float(), dim=-1)
        preds = torch.argmax(probs, dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())
        all_probs.append(probs[:, 1].cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    return y_true, y_pred, y_prob


def compute_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    # FPR: de todos los negativos reales (non_violence), cuántos se
    # clasificaron incorrectamente como violence.
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    # FNR: de todos los positivos reales (violence), cuántos se
    # clasificaron incorrectamente como non_violence.
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "balanced_accuracy": float((recall + (1.0-fpr))/2),
        "n_samples": int(len(y_true)),
    }


def plot_confusion_matrix(cm, output_path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    freeze=None
    if args.freeze_path:
        from external_validation import verify_freeze
        freeze=verify_freeze(args.freeze_path,args.model_path,args.manifest_path,args.processor_path)
        if args.processor_path is None or args.split!='rlvs_test' or args.seed!=42 or args.batch_size!=4:
            raise ValueError('La ejecución externa debe usar el procesador, split, semilla y batch del protocolo.')
        if args.base_model_revision!=freeze['base_model_revision']:
            raise ValueError('Revisión base distinta del cierre.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_info = inspect_manifest(args.manifest_path, [args.split])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in (f"resultados_{args.output_prefix}.json",
                 f"matriz_confusion_{args.output_prefix}.png",
                 f"predicciones_{args.output_prefix}.csv"):
        if (output_dir / name).exists():
            raise FileExistsError(f"Resultado existente: {output_dir / name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[evaluate] device={device} | fp16_autocast={use_amp}")

    print(f"[evaluate] Cargando split='{args.split}' desde: {args.manifest_path}")
    # augment=False: nunca se augmenta la evaluación, sin importar el split usado.
    test_dataset = ViolenceVideoDataset(
        manifest_path=args.manifest_path,
        split=args.split,
        augment=False,
        error_log_path=args.error_log_path,
        processor=VideoMAEImageProcessor.from_pretrained(args.processor_path or args.base_model_name,
                                                        revision=args.base_model_revision),
    )
    print(f"[evaluate] Muestras evaluadas: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_skip_none,
    )

    print(f"[evaluate] Cargando modelo desde: {args.model_path}")
    model, load_info = build_model(args.model_path, args.base_model_name, num_labels=2,
                                  revision=args.base_model_revision)
    model.to(device)

    start = time.time()
    y_true, y_pred, y_prob = run_inference(model, test_loader, device, use_amp)
    elapsed = time.time() - start
    print(
        f"[evaluate] Inferencia completa en {elapsed:.1f}s sobre {len(y_true)} muestras"
    )

    metrics = compute_metrics(y_true, y_pred)
    if len(y_true) != len(test_dataset):
        raise RuntimeError("La evaluación no cubrió todas las muestras solicitadas.")
    metrics["seed"] = args.seed
    metrics["evaluation_role"] = 'external_exploratory' if freeze else ("internal_validation" if args.split == "val" else "evaluation")
    metrics['processor_path']=args.processor_path or args.base_model_name
    metrics['base_model_revision']=args.base_model_revision
    if freeze:
        verify_freeze(args.freeze_path,args.model_path,args.manifest_path,args.processor_path)
        metrics['freeze_sha256']=file_sha256(args.freeze_path)
    metrics["data_info"] = data_info
    metrics["n_requested"] = len(test_dataset)
    metrics["n_discarded"] = len(test_dataset) - len(y_true)
    predictions_path = output_dir / f"predicciones_{args.output_prefix}.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "label", "prediction", "probability_violence"])
        for sample, label, prediction, probability in zip(test_dataset.samples, y_true, y_pred, y_prob):
            writer.writerow([sample["path"], int(label), int(prediction), float(probability)])
    metrics["predictions_path"] = str(predictions_path)
    metrics["model_path"] = str(args.model_path)
    metrics["load_info"] = load_info
    metrics["manifest_path"] = str(args.manifest_path)
    metrics["split_used"] = args.split
    metrics["batch_size"] = args.batch_size
    metrics["device"] = str(device)
    metrics["fp16_autocast"] = use_amp
    metrics["inference_time_sec"] = elapsed
    metrics["label_names"] = LABEL_NAMES

    results_path = output_dir / f"resultados_{args.output_prefix}.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[evaluate] Resultados guardados en: {results_path}")
    write_json(output_dir/f'entorno_{args.output_prefix}.json',environment_info())

    cm_path = output_dir / f"matriz_confusion_{args.output_prefix}.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        cm_path,
        title=f"Matriz de confusión ({args.output_prefix})",
    )
    print(f"[evaluate] Matriz de confusión guardada en: {cm_path}")

    print("\n=== Resumen ===")
    for k in ["accuracy", "precision", "recall", "f1_score", "fpr", "fnr"]:
        print(f"{k}: {metrics[k]:.4f}")


if __name__ == "__main__":
    main()
