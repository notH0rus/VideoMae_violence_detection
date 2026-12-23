"""
predict.py
==========
Etapa 7 - Script de inferencia para un solo video.

Uso:
    python src/predict.py --video ruta/al/video.mp4
    python src/predict.py --video clip.avi --checkpoint checkpoints/best_model.pt
    python src/predict.py --video clip.avi --device cpu

Carga por defecto el T1 de la ejecución RWF publicada a través de ViolenceDetector
(inference.py), aplica el mismo preprocesamiento de la Etapa 2 (16 frames
uniformes, resize y normalización con VideoMAEImageProcessor), y devuelve
la clase predicha, la confianza y el tiempo de inferencia. Imprime el
resultado en consola en formato JSON.
"""

import argparse
import json
import sys
from pathlib import Path

from inference import MODEL_NAME_DEFAULT, ViolenceDetector

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / 'runs/rwf_final_20261106T034838970246Z/checkpoints/best_model.pt'


def main():
    parser = argparse.ArgumentParser(
        description="Predice violencia/no violencia en un solo video."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Ruta al archivo de video (.mp4, .avi, etc.)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Ruta al checkpoint; por defecto se utiliza el T1 RWF publicado.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_NAME_DEFAULT,
        help="Checkpoint base de HuggingFace usado como arquitectura "
        f"(default: {MODEL_NAME_DEFAULT})",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=[None, "cpu", "cuda"],
        help="Dispositivo a usar (default: autodetecta CUDA si está disponible)",
    )
    args = parser.parse_args()

    try:
        detector = ViolenceDetector(
            checkpoint_path=args.checkpoint,
            model_name=args.model_name,
            device=args.device,
        )
        result = detector.predict(args.video)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    except Exception as e:
        # Igual imprimimos JSON en caso de error, para que el script sea
        # fácil de invocar desde otro proceso/pipeline sin parsear texto libre.
        error_result = {"error": str(e), "video": args.video}
        print(json.dumps(error_result, indent=2, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
