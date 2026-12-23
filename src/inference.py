"""
inference.py
============
Etapa 7 - Lógica de inferencia empaquetada en ViolenceDetector.
Etapa 8 - Se agrega predict_from_frames() para poder alimentar frames ya
          capturados en memoria (buffer en vivo) sin pasar por disco.
          La lógica de la Etapa 7 (predict(), uso por CLI/archivo) no se
          modifica en su comportamiento externo: predict.py sigue
          funcionando exactamente igual que antes.

SUPUESTOS que hace este módulo (ajústalos si tu Etapa 3-6 hizo algo distinto):
  - El modelo es VideoMAEForVideoClassification con num_labels=2, cargado
    inicialmente desde el checkpoint base de HuggingFace
    (MCG-NJU/videomae-base-finetuned-kinetics) y luego con los pesos
    fine-tuneados sobrescritos desde checkpoints/best_model.pt.
  - El mapeo de labels es el mismo que se usó en video_dataset.py (Etapa 2):
        0 -> "non_violence" ("No violencia")
        1 -> "violence"     ("Violencia")
  - El preprocesamiento es idéntico al de la Etapa 2: 16 frames muestreados
    uniformemente con decord + VideoMAEImageProcessor (sin augmentaciones,
    porque esto es inferencia, no entrenamiento).
  - El checkpoint (`best_model.pt`) puede estar guardado en alguno de estos
    formatos comunes; ViolenceDetector detecta cuál es automáticamente:
      a) state_dict "plano": torch.save(model.state_dict(), path)
      b) dict con clave "model_state_dict" o "state_dict" (p.ej. si guardaste
         también optimizer, epoch, métricas, etc. junto con el modelo)
      c) el objeto del modelo completo: torch.save(model, path)
    Si tu formato real es distinto, ajusta `_load_checkpoint_into_model`.

Uso típico (archivo, Etapa 7):
    from inference import ViolenceDetector

    detector = ViolenceDetector(checkpoint_path="checkpoints/best_model.pt")
    result = detector.predict("clip.mp4")
    print(result)

Uso típico (frames en memoria, Etapa 8 - stream en vivo):
    # frames: lista de exactamente `detector.num_frames` arrays numpy
    # (H, W, C) uint8 RGB, ya muestreados desde el buffer circular
    # (ver inference_worker.py, que hace ese muestreo antes de llamar aquí).
    result = detector.predict_from_frames(frames)
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
except ImportError as e:
    raise ImportError(
        "Se necesita 'decord' instalado (ver requirements.txt de la Etapa 0)."
    ) from e

from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor, VideoMAEConfig
from experiment_utils import file_sha256

NUM_FRAMES_DEFAULT = 16
MODEL_NAME_DEFAULT = "MCG-NJU/videomae-base-finetuned-kinetics"

# Debe coincidir con LABEL_TO_INT de video_dataset.py (Etapa 2).
ID_TO_LABEL = {0: "non_violence", 1: "violence"}
ID_TO_LABEL_ES = {0: "No violencia", 1: "Violencia"}


class ViolenceDetector:
    def __init__(
        self,
        checkpoint_path,
        model_name=MODEL_NAME_DEFAULT,
        num_frames=NUM_FRAMES_DEFAULT,
        device=None,
    ):
        """
        checkpoint_path: ruta a best_model.pt (pesos fine-tuneados, Etapa 3-6).
        model_name: checkpoint base de HuggingFace usado como arquitectura
                    de partida (debe ser el mismo que usaste al entrenar).
        num_frames: cantidad de frames por clip (16, igual que en Etapa 2).
        device: "cuda", "cpu" o None (autodetecta).
        """
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"No se encontró el checkpoint en: {self.checkpoint_path}"
            )

        self.num_frames = num_frames
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        saved_processor = self.checkpoint_path.parent / 'best_model_hf'
        processor_source = saved_processor if (saved_processor/'preprocessor_config.json').exists() else model_name
        self.processor = VideoMAEImageProcessor.from_pretrained(processor_source)

        # num_labels=2 asume clasificación binaria violencia/no_violencia
        # (ver supuestos al inicio del archivo). Si tu Etapa 3 usó otra
        # cantidad de clases, ajusta este valor.
        if (saved_processor/'config.json').exists():
            config = VideoMAEConfig.from_pretrained(saved_processor, local_files_only=True)
            if config.num_labels != 2:
                raise ValueError('El checkpoint debe tener una configuración binaria.')
            self.model = VideoMAEForVideoClassification(config)
        else:
            self.model = VideoMAEForVideoClassification.from_pretrained(
                model_name, num_labels=2, ignore_mismatched_sizes=True,
            )
        self._load_checkpoint_into_model(self.checkpoint_path)

        self.model.to(self.device)
        self.model.eval()

    # -- Carga de checkpoint, tolerante a varios formatos -------------------

    def _load_checkpoint_into_model(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.checkpoint_identity = {'path': str(Path(checkpoint_path).resolve()),
                                    'sha256': file_sha256(checkpoint_path),
                                    'run_id': checkpoint.get('run_id') if isinstance(checkpoint,dict) else None,
                                    'epoch': checkpoint.get('epoch') if isinstance(checkpoint,dict) else None}

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                # Parece ser un state_dict "plano" (nombre_parametro -> tensor)
                state_dict = checkpoint
            else:
                raise ValueError(
                    f"No se reconoce el formato del checkpoint en {checkpoint_path}. "
                    "Claves encontradas: "
                    + ", ".join(list(checkpoint.keys())[:10])
                    + ". Ajusta _load_checkpoint_into_model() en inference.py "
                    "para tu formato real."
                )
        elif hasattr(checkpoint, "state_dict"):
            # Se guardó el objeto del modelo completo (torch.save(model, path))
            state_dict = checkpoint.state_dict()
        else:
            raise ValueError(
                f"No se reconoce el tipo de objeto cargado desde {checkpoint_path}: "
                f"{type(checkpoint)}. Ajusta _load_checkpoint_into_model() en inference.py."
            )

        missing, unexpected = self.model.load_state_dict(state_dict, strict=True)
        if missing:
            print(
                f"⚠️  Advertencia: {len(missing)} parámetros del modelo no se "
                f"encontraron en el checkpoint (quedaron con su valor por defecto)."
            )
        if unexpected:
            print(
                f"⚠️  Advertencia: {len(unexpected)} claves del checkpoint no se "
                f"usaron (no existen en la arquitectura actual del modelo)."
            )

    # -- Preprocesamiento (idéntico a la Etapa 2, sin augmentaciones) -------

    def _sample_frame_indices(self, total_frames):
        indices = np.linspace(0, max(total_frames - 1, 0), self.num_frames)
        return indices.astype(int).tolist()

    def _load_video_frames(self, video_path):
        vr = VideoReader(str(video_path))
        total_frames = len(vr)
        if total_frames == 0:
            raise RuntimeError("El video no tiene frames (total_frames=0)")
        indices = self._sample_frame_indices(total_frames)
        frames = vr.get_batch(indices).asnumpy()  # (num_frames, H, W, C) uint8 RGB
        return [frames[i] for i in range(frames.shape[0])]

    def _frames_to_pixel_values(self, frames):
        """
        frames: lista/secuencia de arrays numpy (H, W, C) uint8 RGB. Debe
        tener longitud == self.num_frames (tanto si vienen de un archivo
        como si vienen ya muestreados desde el buffer en vivo).
        No lee ni escribe nada a disco: es el punto de unión entre el
        camino "archivo" (Etapa 7) y el camino "frames en memoria"
        (Etapa 8).
        """
        processed = self.processor(list(frames), return_tensors="pt")
        pixel_values = processed["pixel_values"]  # (1, num_frames, 3, 224, 224)
        return pixel_values.to(self.device)

    def _preprocess(self, video_path):
        frames = self._load_video_frames(video_path)
        return self._frames_to_pixel_values(frames)

    # -- Predicción -----------------------------------------------------------

    def _predict_from_pixel_values(self, pixel_values, source):
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
            logits = outputs.logits  # (1, 2)
            probs = F.softmax(logits, dim=-1).squeeze(0)  # (2,)

        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()

        label_index = int(torch.argmax(probs).item())
        confidence = float(probs[label_index].item())

        return {
            "video": source,
            "predicted_class": ID_TO_LABEL[label_index],
            "predicted_class_es": ID_TO_LABEL_ES[label_index],
            "label_index": label_index,
            "confidence": round(confidence, 4),
            "probabilities": {
                ID_TO_LABEL[i]: round(float(probs[i].item()), 4)
                for i in range(len(probs))
            },
            "inference_time_sec": round(t1 - t0, 4),
            "checkpoint": self.checkpoint_identity,
        }

    def predict(self, video_path):
        """
        Etapa 7 - predicción sobre un archivo de video en disco.
        Devuelve un dict con:
          video, predicted_class, predicted_class_es, label_index,
          confidence, probabilities, inference_time_sec
        (inference_time_sec mide solo el forward, no la lectura del video,
        igual que antes de este refactor).
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"No se encontró el video: {video_path}")

        pixel_values = self._preprocess(video_path)
        return self._predict_from_pixel_values(pixel_values, source=str(video_path))

    def predict_from_frames(self, frames):
        """
        Etapa 8 - predicción sobre frames ya en memoria (stream en vivo).

        frames: lista de exactamente self.num_frames arrays numpy
        (H, W, C) uint8 RGB, ya muestreados uniformemente desde el buffer
        circular por quien llama (inference_worker.py) usando el mismo
        criterio de muestreo que video_dataset.py/_sample_frame_indices.
        No lee ni escribe nada a disco.

        Devuelve el mismo formato de dict que predict(), con
        "video" = "live_stream".
        """
        if len(frames) != self.num_frames:
            raise ValueError(
                f"Se esperaban {self.num_frames} frames, se recibieron "
                f"{len(frames)}. El muestreo a {self.num_frames} frames debe "
                "hacerse antes de llamar a predict_from_frames (ver "
                "inference_worker.py)."
            )
        pixel_values = self._frames_to_pixel_values(frames)
        return self._predict_from_pixel_values(pixel_values, source="live_stream")
