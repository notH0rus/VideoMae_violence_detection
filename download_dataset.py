"""
download_dataset.py
====================
Etapa 1 - RWF-2000.

IMPORTANTE: este script NO descarga el dataset automáticamente. A la fecha
(agosto 2026), el repositorio oficial de RWF-2000
(https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
indica explícitamente que los videos no están disponibles públicamente por
motivos de privacidad. No existe un link oficial de descarga directa ni un
formulario público confirmado.

Lee INSTRUCCIONES_DESCARGA.md en esta misma carpeta para el procedimiento
recomendado (contactar a los autores vía Issues de GitHub, verificar
convenios institucionales, o usar un dataset alternativo como plan B).

Lo que SÍ hace este script:
  - Verifica si el dataset ya existe en la ruta indicada, con la estructura
    de carpetas esperada (split/clase).
  - Si falta algo, te dice exactamente qué falta y te remite a las
    instrucciones, en vez de fallar en silencio o simular una descarga.

Uso:
    python download_dataset.py --dataset-root /ruta/a/RWF-2000
"""

import argparse
import sys
from pathlib import Path

# Nombres de carpeta de split y clase que el script reconoce (case-insensitive).
# Se puede ampliar si tu copia del dataset usa otros nombres.
SPLIT_ALIASES = {"train", "val", "validation", "test"}
CLASS_ALIASES = {
    "fight": "violence",
    "violence": "violence",
    "violent": "violence",
    "nonfight": "non_violence",
    "non-fight": "non_violence",
    "nonviolence": "non_violence",
    "non_violence": "non_violence",
    "nonviolent": "non_violence",
}

VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}


def find_dataset_structure(dataset_root: Path):
    """
    Recorre dataset_root buscando carpetas split/clase reconocidas.
    Devuelve un dict: {split: {clase_normalizada: [rutas_de_video, ...]}}
    """
    structure = {}
    if not dataset_root.exists():
        return structure

    for split_dir in sorted(dataset_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split_name = split_dir.name.lower()
        if split_name not in SPLIT_ALIASES:
            continue

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_key = class_dir.name.lower().replace(" ", "")
            normalized_class = CLASS_ALIASES.get(class_key)
            if normalized_class is None:
                continue

            videos = [
                p
                for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            ]
            structure.setdefault(split_name, {})[normalized_class] = videos

    return structure


def print_instructions_reference(script_dir: Path):
    instructions_path = script_dir / "INSTRUCCIONES_DESCARGA.md"
    print("\n" + "=" * 70)
    print("El dataset no está listo en la ruta indicada.")
    print("=" * 70)
    if instructions_path.exists():
        print(f"Lee las instrucciones completas en:\n  {instructions_path}")
    else:
        print("No se encontró INSTRUCCIONES_DESCARGA.md junto a este script.")
    print("\nResumen rápido:")
    print("  - RWF-2000 no tiene descarga pública automatizable a la fecha.")
    print("  - Debes solicitar acceso a los autores (Issue en el repo oficial)")
    print("    o conseguirlo por convenio institucional.")
    print(
        "  - Repo oficial: https://github.com/mchengny/"
        "RWF2000-Video-Database-for-Violence-Detection"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Verifica si el dataset RWF-2000 ya está disponible localmente."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="./datasets/RWF-2000",
        help="Ruta a la carpeta raíz del dataset (default: ./datasets/RWF-2000)",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    script_dir = Path(__file__).resolve().parent

    print(f"Buscando dataset en: {dataset_root}")
    structure = find_dataset_structure(dataset_root)

    if not structure:
        print_instructions_reference(script_dir)
        sys.exit(1)

    total_videos = 0
    print("\nEstructura detectada:")
    for split, classes in structure.items():
        for cls, videos in classes.items():
            print(f"  {split}/{cls}: {len(videos)} videos")
            total_videos += len(videos)

    if total_videos == 0:
        print("\n⚠️  Se encontraron carpetas con la estructura esperada, pero")
        print("   están vacías (0 videos). Revisa que la descarga/copia esté completa.")
        print_instructions_reference(script_dir)
        sys.exit(1)

    print(f"\n✅ Dataset encontrado: {total_videos} videos en total.")
    print(
        f"Puedes continuar con: python explore_dataset.py --dataset-root {dataset_root}"
    )


if __name__ == "__main__":
    main()
