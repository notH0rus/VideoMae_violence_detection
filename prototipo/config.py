"""
config.py
=========
Etapa 8 - Parámetros de configuración del prototipo en vivo, centralizados
en un solo lugar. Todos son sobreescribibles por variable de entorno para
no tener que tocar código al probar valores distintos (sub-etapa 8.7).

Cómo se llegó a los valores por defecto:

  BUFFER_DURATION_SEC:
      Los clips RWF de entrenamiento tienen aproximadamente 5s.
      Se deja un margen sobre eso (6.0s) para que,
      aunque la captura tenga jitter de red (frames que llegan tarde o se
      pierden), el worker de inferencia siempre tenga al menos ~5s de
      video real para muestrear los 16 frames.

  INFERENCE_INTERVAL_SEC:
      Se deja 2.0s como valor inicial del prototipo. El tiempo real del
      sistema debe medirse con captura, preprocesamiento, forward y entrega
      incluidos. Las métricas offline de la tesis no validan esta latencia.

  SMOOTHING_WINDOW:
      3 predicciones recientes, con voto de mayoría (2 de 3), tal como
      describe el documento de la etapa.

  CONFIDENCE_THRESHOLD:
      0.6 como punto de partida. Por debajo de esto, el estado mostrado es
      "uncertain" en vez de forzar violence/non_violence. Ajustar en 8.7
      mediante un protocolo propio. Este valor no se utiliza en la
      evaluación offline T0/T1, que mantiene argmax y umbral equivalente 0.5.

Ver README.md de esta etapa para instrucciones de calibración.
"""

import os
from pathlib import Path


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_str(name, default):
    return os.environ.get(name, default)


# --- Cámara -----------------------------------------------------------
# URL del stream MJPEG expuesto por la app "IP Webcam" en el celular.
# Reemplazar <ip_celular> por la IP real que muestra la app al arrancar
# el servidor (ambos dispositivos deben estar en la misma red Wi-Fi/LAN).
CAMERA_URL = _env_str("CAMERA_URL", "http://100.75.100.111:4444/video/mjpeg")

# --- Buffer circular de frames ------------------------------------------
BUFFER_DURATION_SEC = _env_float("BUFFER_DURATION_SEC", 6.0)

# --- Worker de inferencia -------------------------------------------------
INFERENCE_INTERVAL_SEC = _env_float("INFERENCE_INTERVAL_SEC", 2.0)
SMOOTHING_WINDOW = _env_int("SMOOTHING_WINDOW", 3)
CONFIDENCE_THRESHOLD = _env_float("CONFIDENCE_THRESHOLD", 0.6)

# Frames por clip que espera el modelo (debe coincidir con Etapa 2 y 7).
NUM_FRAMES = _env_int("NUM_FRAMES", 16)

# --- Modelo ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = _env_str("CHECKPOINT_PATH", str(PROJECT_ROOT / 'runs/rwf_final_20261106T034838970246Z/checkpoints/best_model.pt'))
MODEL_NAME = _env_str("MODEL_NAME", "MCG-NJU/videomae-base-finetuned-kinetics")
DEVICE = (
    os.environ.get("DEVICE") or None
)  # None -> autodetecta cuda/cpu en inference.py

# --- Servidor web -----------------------------------------------------
HOST = _env_str("HOST", "0.0.0.0")
PORT = _env_int("PORT", 8000)

STATIC_DIR = Path(__file__).parent / "static"
