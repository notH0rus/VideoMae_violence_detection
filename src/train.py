"""
train.py
========
Etapa 4 - Fine-Tuning (parcial) de VideoMAEForVideoClassification, adaptado
a una GPU con VRAM limitada (RTX 3060, 12GB reales según check_environment.py
de la Etapa 0).

Estrategias usadas para que el entrenamiento quepa en 12GB de VRAM:
  1. batch_size efectivo pequeño (--batch_size, default 2) combinado con
     --gradient_accumulation_steps (default 8) para simular un batch mayor
     (batch efectivo = batch_size * gradient_accumulation_steps) sin pagar
     el costo de memoria de un batch grande de una sola pasada.
  2. Mixed precision (fp16) con torch.cuda.amp.autocast + GradScaler.
  3. Congelamiento parcial del encoder: --freeze_layers N congela los
     primeros N bloques transformer de `model.videomae.encoder.layer`
     (además de `model.videomae.embeddings`, que siempre se congela cuando
     freeze_layers > 0). Solo los últimos bloques + fc_norm + classifier
     quedan entrenables. Esto es Fine-Tuning PARCIAL, no completo.
  4. --gradient_checkpointing (activado por defecto) para reducir el
     consumo de memoria de activaciones a costa de algo de tiempo de
     cómputo extra.

Arquitectura real verificada contra transformers==4.45.2
(MCG-NJU/videomae-base-finetuned-kinetics tiene 12 bloques,
config.num_hidden_layers=12):
    model.videomae.embeddings         <- patch embeddings + pos embeddings
    model.videomae.encoder.layer[i]   <- i in [0, num_hidden_layers)
    model.fc_norm                     <- LayerNorm antes de la cabeza
    model.classifier                  <- Linear(hidden_size, num_labels)

Uso (entrenamiento real, Etapa 4 completa):
    python train.py --epochs 10 --batch_size 2 --gradient_accumulation_steps 8 \
        --freeze_layers 8 --lr 3e-5

Uso (prueba rápida del pipeline, PEDIDO EXPLÍCITAMENTE antes de correr el
entrenamiento completo):
    python train.py --dry_run

Entregables:
    runs/<experimento>/checkpoints/best_model.pt        <- checkpoint "crudo" (state_dict + metadata)
    runs/<experimento>/checkpoints/best_model_hf/       <- mismo mejor modelo en formato HuggingFace
                                         (para reutilizar directo en evaluate.py, Etapa 6)
    runs/<experimento>/historial_entrenamiento.csv <- epoch, train_loss, val_loss, tiempo_epoca_seg

    python train.py \
    --epochs 15 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --lr 1e-5 \
    --weight_decay 0.05 \
    --freeze_layers 10 \
    --warmup_ratio 0.2
"""

import argparse
import csv
import time
import json
import math
import random
from datetime import datetime, timezone

import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import VideoMAEForVideoClassification, get_linear_schedule_with_warmup

from video_dataset import ViolenceVideoDataset, collate_skip_none

from experiment_utils import inspect_manifest, file_sha256, state_dict_sha256, environment_info, write_json

LABEL_NAMES = ["non_violence", "violence"]


# ---------------------------------------------------------------------------
# Argumentos
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-Tuning parcial de VideoMAE para detección de violencia (Etapa 4)."
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="MCG-NJU/videomae-base-finetuned-kinetics",
        help="Checkpoint base de HuggingFace desde el que se parte el Fine-Tuning.",
    )
    p.add_argument("--manifest_path", type=str, default="dataset_manifest_rwf_clean.csv")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument(
        "--val_split",
        type=str,
        default="val",
        help=(
            "Split usado para validación durante el entrenamiento ("
            "selección de mejor checkpoint). Con el manifiesto "
            "actual (train/val, sin test) esto es 'val'."
        ),
    )

    # Hiperparámetros de optimización
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument(
        "--batch_size", type=int, default=2, help="Batch físico por forward/backward."
    )
    p.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Batch efectivo = batch_size * gradient_accumulation_steps.",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=3e-5,
        help="Learning rate (rango sugerido 1e-5 a 5e-5).",
    )
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Fracción de los pasos totales de optimización usados como warm-up lineal.",
    )
    p.add_argument(
        "--max_grad_norm", type=float, default=1.0, help="Clipping de gradiente."
    )

    # Congelamiento parcial
    p.add_argument(
        "--freeze_layers",
        type=int,
        default=8,
        help=(
            "Cuántos de los primeros bloques del encoder (model.videomae."
            "encoder.layer) congelar. 0 = Fine-Tuning completo (nada "
            "congelado, salvo que uses --freeze_embeddings). El modelo "
            "base tiene 12 bloques; valores típicos para 12GB de VRAM: 8-10."
        ),
    )
    p.add_argument(
        "--freeze_embeddings",
        action="store_true",
        default=None,
        help=(
            "Forzar congelar/no congelar model.videomae.embeddings "
            "explícitamente. Por defecto (None) se congela si "
            "--freeze_layers > 0."
        ),
    )

    # Memoria / precisión
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=True,
        help="Activar gradient checkpointing (activado por defecto).",
    )
    p.add_argument(
        "--no_gradient_checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
        help="Desactivar gradient checkpointing.",
    )
    p.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Usar mixed precision fp16 con GradScaler (activado por defecto en GPU).",
    )
    p.add_argument(
        "--no_fp16",
        action="store_false",
        dest="fp16",
        help="Desactivar mixed precision.",
    )

    # Dataloader
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--error_log_path", type=str, default="dataset_errors.log")

    # Salidas
    p.add_argument("--run_dir", default=None, help="Carpeta nueva para todos los resultados del experimento.")
    p.add_argument("--checkpoint_dir", type=str, default=None)
    p.add_argument("--history_csv", type=str, default=None)

    # Dry run
    p.add_argument(
        "--dry_run",
        action="store_true",
        help=(
            "Modo de prueba rápida del pipeline: usa solo 10 videos de train "
            "(y hasta 4 de val), 1 época, y batch_size/accumulation reducidos "
            "a 1. No representa un entrenamiento real, solo valida que el "
            "código corre de punta a punta sin esperar horas."
        ),
    )
    p.add_argument("--dry_run_train_samples", type=int, default=10)
    p.add_argument("--dry_run_val_samples", type=int, default=4)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument('--training_mode', choices=['partial', 'classifier_only'], default='partial')
    p.add_argument('--initial_checkpoint', default=None, help='Estado inicial exacto para una comparación pareada.')
    p.add_argument('--model_revision', default=None)
    p.add_argument('--processor_path', default=None)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Congelamiento parcial del encoder
# ---------------------------------------------------------------------------


def apply_partial_freeze(model, freeze_layers, freeze_embeddings=None):
    """
    Congela (requires_grad=False):
      - model.videomae.embeddings, si freeze_embeddings es True, o si es
        None (default) y freeze_layers > 0.
      - Los primeros `freeze_layers` bloques de model.videomae.encoder.layer.

    Deja siempre entrenables:
      - Los bloques restantes del encoder.
      - model.fc_norm (si existe) y model.classifier (la cabeza siempre se
        entrena, sin importar freeze_layers).

    Devuelve un dict con el conteo de parámetros totales/entrenables para
    loguear y dejar constancia en la tesis de qué fracción del modelo se
    ajustó realmente.
    """
    encoder_layers = model.videomae.encoder.layer
    n_layers = len(encoder_layers)
    if freeze_layers < 0 or freeze_layers > n_layers:
        raise ValueError(
            f"--freeze_layers debe estar entre 0 y {n_layers} (el modelo tiene "
            f"{n_layers} bloques), recibido: {freeze_layers}"
        )

    should_freeze_embeddings = (
        freeze_layers > 0 if freeze_embeddings is None else freeze_embeddings
    )

    # 1) Por defecto, todo entrenable.
    for p in model.parameters():
        p.requires_grad = True

    # 2) Congelar embeddings si corresponde.
    if should_freeze_embeddings:
        for p in model.videomae.embeddings.parameters():
            p.requires_grad = False

    # 3) Congelar los primeros N bloques del encoder.
    for i, layer in enumerate(encoder_layers):
        if i < freeze_layers:
            for p in layer.parameters():
                p.requires_grad = False

    # 4) La cabeza (fc_norm + classifier) siempre entrenable.
    if getattr(model, "fc_norm", None) is not None:
        for p in model.fc_norm.parameters():
            p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "n_encoder_layers": n_layers,
        "frozen_layers": freeze_layers,
        "embeddings_frozen": should_freeze_embeddings,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": 100.0 * trainable_params / total_params,
    }


def build_model(model_name, freeze_layers, freeze_embeddings, gradient_checkpointing,
                training_mode='partial', initial_checkpoint=None, revision=None):
    id2label = {i: name for i, name in enumerate(LABEL_NAMES)}
    label2id = {name: i for i, name in enumerate(LABEL_NAMES)}
    model = VideoMAEForVideoClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        revision=revision,
    )

    freeze_info = apply_partial_freeze(model, freeze_layers, freeze_embeddings)
    if initial_checkpoint:
        checkpoint = torch.load(initial_checkpoint, map_location='cpu', weights_only=True)
        if checkpoint.get('epoch') != 0:
            raise ValueError('La comparación debe comenzar en un checkpoint de época cero.')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if training_mode == 'classifier_only':
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        freeze_info.update(frozen_layers=len(model.videomae.encoder.layer), embeddings_frozen=True,
                           trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
        freeze_info['trainable_pct'] = 100 * freeze_info['trainable_params'] / freeze_info['total_params']
    freeze_info['training_mode'] = training_mode

    if gradient_checkpointing and training_mode != 'classifier_only':
        model.gradient_checkpointing_enable()
        if freeze_layers > 0 or freeze_info["embeddings_frozen"]:
            # Gotcha conocido de HF/PEFT: si las primeras capas están
            # congeladas (requires_grad=False) y se usa gradient
            # checkpointing, la salida de esas capas puede no llevar
            # requires_grad=True, y el mecanismo de checkpoint necesita que
            # al menos un input del segmento recomputado sí lo tenga para
            # poder recomputar gradientes hacia las capas entrenables
            # siguientes. La solución estándar (la misma que usa
            # peft.prepare_model_for_kbit_training) es forzar
            # requires_grad=True en la salida de embeddings con un forward
            # hook, sin tocar sus pesos (que siguen congelados/no se
            # actualizan porque no están en el optimizador).
            def _force_output_requires_grad(module, inputs, output):
                output.requires_grad_(True)

            model.videomae.embeddings.register_forward_hook(_force_output_requires_grad)

    return model, freeze_info


# ---------------------------------------------------------------------------
# Datasets / dataloaders
# ---------------------------------------------------------------------------


def build_dataloaders(args):
    from transformers import VideoMAEImageProcessor
    processor = VideoMAEImageProcessor.from_pretrained(args.processor_path or args.model_name,
                                                       revision=args.model_revision)
    train_dataset = ViolenceVideoDataset(
        manifest_path=args.manifest_path,
        split=args.train_split,
        augment=True,
        error_log_path=args.error_log_path,
        model_name=args.model_name,
        processor=processor,
    )
    val_dataset = ViolenceVideoDataset(
        manifest_path=args.manifest_path,
        split=args.val_split,
        augment=False,
        error_log_path=args.error_log_path,
        processor=train_dataset.processor,  # reutiliza el mismo processor
    )

    batch_size = args.batch_size
    if args.dry_run:
        n_train = min(args.dry_run_train_samples, len(train_dataset))
        n_val = min(args.dry_run_val_samples, len(val_dataset))
        train_dataset = Subset(train_dataset, list(range(n_train)))
        val_dataset = Subset(val_dataset, list(range(n_val)))
        batch_size = min(batch_size, 1)
        args.batch_size = batch_size  # mantener args consistente para logs posteriores
        print(
            f"[train] --dry_run activo: usando {n_train} muestras de train y "
            f"{n_val} de val, batch_size={batch_size}, epochs=1."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_skip_none,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_skip_none,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.seed + 100000),
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Loops de entrenamiento / validación
# ---------------------------------------------------------------------------


def run_train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    device,
    use_amp,
    grad_accum_steps,
    max_grad_norm,
):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    n_samples = 0

    optimizer.zero_grad(set_to_none=True)
    group_samples = 0
    for step, (pixel_values, labels) in enumerate(loader):
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(pixel_values=pixel_values)
            loss = loss_fn(outputs.logits, labels)
            loss_to_backward = loss * labels.numel()

        if use_amp:
            scaler.scale(loss_to_backward).backward()
        else:
            loss_to_backward.backward()

        group_samples += labels.numel()
        is_last_batch = step == len(loader) - 1
        if (step + 1) % grad_accum_steps == 0 or is_last_batch:
            if use_amp:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(group_samples)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_grad_norm
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                did_step = scaler.get_scale() >= old_scale
            else:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(group_samples)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_grad_norm
                )
                optimizer.step()
                did_step = True
            if did_step:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0

        total_loss += loss.item() * labels.numel()
        n_samples += labels.numel()

    return total_loss / max(n_samples, 1)


@torch.no_grad()
def run_val_epoch(model, loader, device, use_amp):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    n_samples = 0

    for pixel_values, labels in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(pixel_values=pixel_values)
            loss = loss_fn(outputs.logits, labels)

        total_loss += loss.item() * labels.numel()
        n_samples += labels.numel()

    return total_loss / max(n_samples, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    if args.train_split == args.val_split:
        raise ValueError("Entrenamiento y validación deben ser splits diferentes.")
    if args.num_workers == 0 and args.initial_checkpoint:
        # La comparación usa workers para aislar la aleatoriedad de aumentación de la del modelo.
        raise ValueError('Para comparación pareada usa al menos un worker.')
    if min(args.epochs, args.batch_size, args.gradient_accumulation_steps,
           args.dry_run_train_samples, args.dry_run_val_samples) < 1:
        raise ValueError("Épocas, batch y acumulación deben ser positivos.")
    if not 0 <= args.warmup_ratio <= 1 or args.lr <= 0 or args.num_workers < 0:
        raise ValueError("Configuración de optimización o workers inválida.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.dry_run:
        args.epochs = 1
        args.gradient_accumulation_steps = 1
        print("[train] --dry_run activo: epochs=1, gradient_accumulation_steps=1.")

    data_info = inspect_manifest(args.manifest_path,
                                 [args.train_split, args.val_split], check_content=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / (("dry_run_" if args.dry_run else "rwf_") + run_id)
    if args.dry_run and (args.checkpoint_dir or args.history_csv):
        raise ValueError("dry_run usa salidas aisladas; no especifiques checkpoint_dir/history_csv.")
    args.checkpoint_dir = args.checkpoint_dir or str(run_dir / "checkpoints")
    args.history_csv = args.history_csv or str(run_dir / "historial_entrenamiento.csv")
    args.error_log_path = str(run_dir / "dataset_errors.log")
    targets = [Path(args.checkpoint_dir) / "best_model.pt",
               Path(args.checkpoint_dir) / "best_model_hf",
               Path(args.checkpoint_dir) / "initial_model.pt", Path(args.history_csv)]
    if any(path.exists() for path in targets):
        raise FileExistsError("La salida ya existe; elige un nuevo directorio de experimento.")
    run_dir.mkdir(parents=True, exist_ok=False)
    Path(args.history_csv).parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment.json").write_text(json.dumps({
        "run_id": run_id, "args": vars(args), "data_info": data_info,
        "torch_version": str(torch.__version__),
        "evaluation_role": "internal_validation",
    }, indent=2), encoding="utf-8")
    write_json(run_dir / 'entorno.json', environment_info())
    print(f"[train] Experimento: {run_dir}")


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.fp16 and device.type == "cuda"
    print(
        f"[train] device={device} | fp16_autocast={use_amp} | gradient_checkpointing={args.gradient_checkpointing}"
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] Cargando datos: manifest={args.manifest_path} | train_split={args.train_split} | val_split={args.val_split}"
    )
    train_loader, val_loader = build_dataloaders(args)
    print(
        f"[train] Batches por época -> train={len(train_loader)} | val={len(val_loader)}"
    )
    effective_batch = args.batch_size * args.gradient_accumulation_steps
    print(
        f"[train] batch físico={args.batch_size} | accumulation_steps={args.gradient_accumulation_steps} | batch efectivo={effective_batch}"
    )

    print(f"[train] Cargando modelo: {args.model_name}")
    model, freeze_info = build_model(
        args.model_name,
        args.freeze_layers,
        args.freeze_embeddings,
        args.gradient_checkpointing,
        training_mode=args.training_mode, initial_checkpoint=args.initial_checkpoint,
        revision=args.model_revision,
    )
    model.to(device)
    write_json(run_dir / 'initial_identity.json', {
        'state_dict_sha256': state_dict_sha256(model.state_dict()),
        'initial_checkpoint_sha256': file_sha256(args.initial_checkpoint) if args.initial_checkpoint else None,
        'freeze_info': freeze_info})
    print(
        f"[train] Congelamiento parcial -> {freeze_info['frozen_layers']}/{freeze_info['n_encoder_layers']} "
        f"bloques del encoder congelados | embeddings_frozen={freeze_info['embeddings_frozen']}"
    )
    print(
        f"[train] Parámetros entrenables: {freeze_info['trainable_params']:,} / "
        f"{freeze_info['total_params']:,} ({freeze_info['trainable_pct']:.2f}%)"
    )

    torch.save({"epoch": 0, "model_state_dict": model.state_dict(),
                "args": vars(args), "run_id": run_id, "data_info": data_info,
                "freeze_info": freeze_info}, checkpoint_dir / "initial_model.pt")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps))
    total_optimizer_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_optimizer_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )
    print(
        f"[train] Optimizador AdamW lr={args.lr} weight_decay={args.weight_decay} | "
        f"pasos totales={total_optimizer_steps} | warmup_steps={warmup_steps}"
    )

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history_rows = []
    best_val_loss = float("inf")
    best_model_path = checkpoint_dir / "best_model.pt"
    best_model_hf_dir = checkpoint_dir / "best_model_hf"
    cumulative_time = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            device,
            use_amp,
            args.gradient_accumulation_steps,
            args.max_grad_norm,
        )
        val_loss = run_val_epoch(model, val_loader, device, use_amp)
        epoch_time = time.time() - t0
        cumulative_time += epoch_time

        print(
            f"[train] Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | tiempo={epoch_time:.1f}s"
        )
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "tiempo_epoca_seg": epoch_time,
                "cumulative_epoch_sec": cumulative_time,
                "scheduled_optimizer_steps": epoch * steps_per_epoch,
                "completed_optimizer_steps": scheduler.last_epoch,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(
                f"[train] Nuevo mejor val_loss={val_loss:.4f} -> guardando checkpoint"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "run_id": run_id,
                    "data_info": data_info,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "args": vars(args),
                    "freeze_info": freeze_info,
                },
                best_model_path,
            )
            # También en formato HuggingFace, para reutilizar directo con
            # evaluate.py --model_path checkpoints/best_model_hf en la Etapa 6.
            model.save_pretrained(best_model_hf_dir)
            dataset = train_loader.dataset.dataset if args.dry_run else train_loader.dataset
            dataset.processor.save_pretrained(best_model_hf_dir)

        # CSV de historial de entrenamiento
        history_csv_path = Path(args.history_csv)
        with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["epoch", "train_loss", "val_loss", "tiempo_epoca_seg",
                              "cumulative_epoch_sec", "scheduled_optimizer_steps", "completed_optimizer_steps"]
            )
            writer.writeheader()
            for row in history_rows:
                writer.writerow(row)
        print(f"[train] Historial de entrenamiento guardado en: {history_csv_path}")
    write_json(run_dir / 'completed.json', {'epochs_completed': len(history_rows),
               'best_val_loss': best_val_loss, 'cumulative_epoch_sec': cumulative_time,
               'completed_optimizer_steps': scheduler.last_epoch})

    if best_val_loss < float("inf"):
        print(
            f"[train] Mejor modelo: val_loss={best_val_loss:.4f} guardado en "
            f"{best_model_path} y {best_model_hf_dir}"
        )
    else:
        print("[train] ADVERTENCIA: no se guardó ningún checkpoint (¿0 épocas?).")

    if args.dry_run:
        print(
            "\n[train] --dry_run terminó correctamente: el pipeline completo "
            "(datos -> modelo -> forward/backward -> checkpoint -> CSV) corrió "
            "sin errores. Esto NO es un modelo entrenado de verdad; ahora "
            "puedes lanzar el entrenamiento completo sin --dry_run."
        )


if __name__ == "__main__":
    main()
