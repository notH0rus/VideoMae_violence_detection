"""
video_dataset.py
=================
Etapa 2 - Preprocesamiento de video y Dataset de PyTorch.

Contiene `ViolenceVideoDataset`, un torch.utils.data.Dataset que:
  1. Lee el manifiesto CSV generado en la Etapa 1 (path, label, split,
     duration_sec, fps) y se queda solo con las filas del split pedido.
  2. Para cada video: lo abre con decord, muestrea 16 frames uniformemente
     espaciados a lo largo de todo el clip.
  3. Si split == "train", aplica augmentaciones leves (flip horizontal +
     recorte aleatorio leve) de forma CONSISTENTE a los 16 frames del clip
     (mismos parámetros aleatorios para todo el clip, no por frame, para no
     romper la coherencia temporal).
  4. Pasa los frames por VideoMAEImageProcessor (resize a 224x224 +
     normalización según las estadísticas con las que se pre-entrenó
     VideoMAE).
  5. Devuelve (pixel_values, label) donde pixel_values tiene shape
     (num_frames, 3, 224, 224) y label es 0 (non_violence) o 1 (violence).

Manejo de errores: por defecto strict=True detiene el procesamiento ante
videos ilegibles, fallos de aumentación o preprocesamiento. strict=False
permite el comportamiento exploratorio anterior: descartar muestras
ilegibles mediante collate_skip_none y continuar sin aumentación si falla.
Los experimentos de entrenamiento/evaluación usan el modo estricto.

NO se implementa aquí el modelo ni el training loop (eso es de otra etapa).
"""

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
except ImportError as e:
    raise ImportError(
        "Se necesita 'decord' instalado para este Dataset (ver requirements.txt "
        "de la Etapa 0)."
    ) from e

from transformers import VideoMAEImageProcessor

LABEL_TO_INT = {"non_violence": 0, "violence": 1}
NUM_FRAMES_DEFAULT = 16
MODEL_NAME_DEFAULT = "MCG-NJU/videomae-base-finetuned-kinetics"


# ---------------------------------------------------------------------------
# Augmentaciones (solo train), aplicadas de forma consistente a todo el clip
# ---------------------------------------------------------------------------


def augment_clip_train(frames_np):
    pil_frames = [Image.fromarray(f) for f in frames_np]

    # 1. Volteo horizontal (50% prob)
    do_flip = random.random() < 0.5

    # 2. Recorte más agresivo (del 70% al 100% del área)
    # Esto obliga al modelo a no depender de los bordes del video
    i, j, h, w = transforms.RandomResizedCrop.get_params(
        pil_frames[0], scale=(0.7, 1.0), ratio=(0.9, 1.1)
    )

    # 3. Jitter de color (Brillo y Contraste)
    # Importante para que no memorice la iluminación de una cámara específica
    color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
    order, brightness, contrast, saturation, hue = color_jitter.get_params(
        color_jitter.brightness,
        color_jitter.contrast,
        color_jitter.saturation,
        color_jitter.hue,
    )

    out = []
    for img in pil_frames:
        img = TF.crop(img, i, j, h, w)
        if do_flip:
            img = TF.hflip(img)
        # Aplicar el mismo cambio de color a todo el clip
        for operation in order:
            if operation == 0 and brightness is not None:
                img = TF.adjust_brightness(img, brightness)
            elif operation == 1 and contrast is not None:
                img = TF.adjust_contrast(img, contrast)
            elif operation == 2 and saturation is not None:
                img = TF.adjust_saturation(img, saturation)
            elif operation == 3 and hue is not None:
                img = TF.adjust_hue(img, hue)
        out.append(np.array(img))
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ViolenceVideoDataset(Dataset):
    def __init__(
        self,
        manifest_path,
        split,
        num_frames=NUM_FRAMES_DEFAULT,
        model_name=MODEL_NAME_DEFAULT,
        augment=None,
        error_log_path="dataset_errors.log",
        processor=None,
        strict=True,
    ):
        """
        manifest_path: ruta a dataset_manifest.csv (Etapa 1).
        split: "train", "val" o "test" — filtra las filas del manifiesto.
        num_frames: cantidad de frames a muestrear por clip (default 16,
                    lo que espera VideoMAE-base).
        model_name: checkpoint de HuggingFace usado para instanciar el
                    VideoMAEImageProcessor (debe coincidir con el modelo que
                    se vaya a usar en el entrenamiento/evaluación).
        augment: True/False para forzar augmentaciones; si es None (default),
                 se activan automáticamente solo cuando split == "train".
        error_log_path: archivo donde se registran los videos que fallan.
        strict: detener la ejecución ante errores (default True).
        processor: instancia ya creada de VideoMAEImageProcessor (opcional,
                   útil para no recrearla en cada Dataset si entrenas varios
                   splits en el mismo script).
        """
        self.strict = strict
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.num_frames = num_frames
        self.augment = (split == "train") if augment is None else augment
        self.error_log_path = Path(error_log_path)

        self.processor = processor or VideoMAEImageProcessor.from_pretrained(model_name)

        self.samples = self._load_manifest()
        if len(self.samples) == 0:
            raise ValueError(
                f"No se encontraron filas con split='{split}' en {self.manifest_path}. "
                "Revisa el manifiesto generado en la Etapa 1."
            )

    def _load_manifest(self):
        samples = []
        with open(self.manifest_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] != self.split:
                    continue
                label_str = row["label"]
                if label_str not in LABEL_TO_INT:
                    raise ValueError(f"Etiqueta desconocida: {label_str!r}")
                samples.append({"path": row["path"], "label": LABEL_TO_INT[label_str]})
        return samples

    def __len__(self):
        return len(self.samples)

    def _log_error(self, path, error):
        with open(self.error_log_path, "a", encoding="utf-8") as f:
            f.write(f"[{self.split}] {path}\t{error}\n")

    def _sample_frame_indices(self, total_frames):
        if self.augment:  # Si es train, añadimos aleatoriedad
            # En lugar de linspace perfecto, desplazamos un poco los puntos
            tick = total_frames / float(self.num_frames)
            offsets = np.array(
                [int(tick / 2.0 + tick * x) for x in range(self.num_frames)]
            )
            # Añadir un pequeño random offset a cada índice
            noise = np.random.randint(-2, 3, size=self.num_frames)
            indices = np.clip(offsets + noise, 0, total_frames - 1)
            return indices.astype(int).tolist()
        else:
            indices = np.linspace(0, max(total_frames - 1, 0), self.num_frames)
            return indices.astype(int).tolist()

    def _load_video_frames(self, path):
        vr = VideoReader(path)
        total_frames = len(vr)
        if total_frames == 0:
            raise RuntimeError("El video no tiene frames (total_frames=0)")
        indices = self._sample_frame_indices(total_frames)
        frames = vr.get_batch(indices).asnumpy()  # (num_frames, H, W, C) uint8 RGB
        return [frames[i] for i in range(frames.shape[0])]

    def __getitem__(self, idx):
        entry = self.samples[idx]
        path = entry["path"]
        label = entry["label"]

        try:
            frames = self._load_video_frames(path)
        except Exception as e:
            self._log_error(path, f"Error al leer video: {e}")
            if self.strict:
                raise RuntimeError(f"No se pudo leer {path}") from e
            return None

        if self.augment:
            try:
                frames = augment_clip_train(frames)
            except Exception as e:
                if self.strict:
                    raise RuntimeError(f"Falló la aumentación de {path}") from e
                # Si la augmentación falla por algún motivo, seguimos con
                # los frames originales sin augmentar en vez de perder la
                # muestra completa.
                self._log_error(
                    path, f"Augmentación falló, se usa clip sin augmentar: {e}"
                )

        try:
            # El VideoMAEImageProcessor espera una lista de frames (o de
            # videos) y hace resize + normalización. Procesamos como un
            # solo video (batch implícito de 1) y luego quitamos esa
            # dimensión de batch con squeeze(0).
            processed = self.processor(list(frames), return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(
                0
            )  # (num_frames, 3, 224, 224)
        except Exception as e:
            self._log_error(path, f"Error en VideoMAEImageProcessor: {e}")
            if self.strict:
                raise RuntimeError(f"Falló el procesamiento de {path}") from e
            return None

        return pixel_values, torch.tensor(label, dtype=torch.long)


def collate_skip_none(batch):
    """
    collate_fn para el DataLoader: descarta las muestras que ViolenceVideoDataset
    devolvió como None (videos corruptos/ilegibles) y arma el batch con el resto.
    Si el batch completo queda vacío, lanza un error explícito en vez de
    devolver tensores vacíos silenciosamente.
    """
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        raise RuntimeError(
            "Todas las muestras de este batch fallaron al cargarse. "
            "Revisa dataset_errors.log."
        )
    pixel_values = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    return pixel_values, labels
