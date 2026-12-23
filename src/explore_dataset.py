"""
explore_dataset.py
===================
Etapa 1 - RWF-2000.

Qué hace este script:
  1. Recorre la estructura de carpetas del dataset (split/clase) y cuenta
     cuántos videos hay por clase y por split.
  2. Intenta leer metadatos (fps, nº de frames, duración) de TODOS los
     videos usando decord (si está instalada) o, si falla/no está
     disponible, opencv como respaldo. Los videos que no se puedan abrir o
     leer se listan en `videos_corruptos.txt` y se excluyen del manifiesto.
  3. Sobre una muestra aleatoria de hasta 20 videos (de los que sí se
     pudieron leer), decodifica el primer frame para reportar resolución, y
     reporta duración promedio, FPS promedio y resolución más común de esa
     muestra.
  4. Genera `dataset_manifest.csv` con columnas:
     path, label (violence/non_violence), split (train/val/test),
     duration_sec, fps — una fila por cada video válido (no corrupto).

Este script NO hace preprocesamiento ni normalización de video, ni arma el
DataLoader de PyTorch: eso queda para una etapa posterior.

Uso:
    python explore_dataset.py --dataset-root /ruta/a/RWF-2000
    python explore_dataset.py --dataset-root /ruta/a/RWF-2000 --sample-size 20
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

# --- Lector de video: decord primero, opencv como respaldo -----------------
try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False

try:
    import cv2

    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

if not HAS_DECORD and not HAS_OPENCV:
    raise ImportError(
        "Se necesita 'decord' u 'opencv-python' instalado para leer video. "
        "Revisa requirements.txt de la Etapa 0."
    )


SPLIT_ALIASES = {"train", "val", "validation", "test"}
SPLIT_NORMALIZE = {"validation": "val"}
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


# --- Descubrimiento de estructura ------------------------------------------


def discover_videos(dataset_root: Path):
    """
    Devuelve una lista de dicts: {"path": Path, "split": str, "label": str}
    recorriendo dataset_root/<split>/<clase>/*.<ext>
    """
    entries = []
    for split_dir in sorted(dataset_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split_key = split_dir.name.lower()
        if split_key not in SPLIT_ALIASES:
            continue
        split_name = SPLIT_NORMALIZE.get(split_key, split_key)

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_key = class_dir.name.lower().replace(" ", "")
            label = CLASS_ALIASES.get(class_key)
            if label is None:
                continue

            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                    entries.append({"path": path, "split": split_name, "label": label})

    return entries


# --- Lectura de metadatos ----------------------------------------------------


def read_metadata_lightweight(path: Path):
    """
    Lectura RÁPIDA (sin decodificar todos los frames) de fps y duración.
    Usada para el manifiesto completo (todos los videos).
    Lanza una excepción si el video no se puede abrir o los metadatos son
    inválidos (fps <= 0, 0 frames, etc.) -> se considera corrupto.
    """
    if HAS_OPENCV:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("No se pudo abrir el video con OpenCV")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps is None or fps <= 0 or frame_count is None or frame_count <= 0:
            raise RuntimeError(f"Metadatos inválidos (fps={fps}, frames={frame_count})")
        duration_sec = frame_count / fps
        return {"fps": float(fps), "duration_sec": float(duration_sec)}

    # Respaldo con decord si no hay opencv
    vr = VideoReader(str(path))
    fps = vr.get_avg_fps()
    frame_count = len(vr)
    if fps is None or fps <= 0 or frame_count <= 0:
        raise RuntimeError(f"Metadatos inválidos (fps={fps}, frames={frame_count})")
    duration_sec = frame_count / fps
    return {"fps": float(fps), "duration_sec": float(duration_sec)}


def read_metadata_full(path: Path):
    """
    Lectura COMPLETA (decodifica al menos un frame) para obtener también
    la resolución real. Usada solo sobre la muestra de videos a reportar,
    porque decodificar frames es más costoso.
    """
    if HAS_DECORD:
        vr = VideoReader(str(path))
        fps = vr.get_avg_fps()
        frame_count = len(vr)
        frame = vr[0].asnumpy()  # fuerza la decodificación de un frame real
        height, width = frame.shape[0], frame.shape[1]
        if fps is None or fps <= 0 or frame_count <= 0:
            raise RuntimeError(f"Metadatos inválidos (fps={fps}, frames={frame_count})")
        duration_sec = frame_count / fps
        return {
            "fps": float(fps),
            "duration_sec": float(duration_sec),
            "width": int(width),
            "height": int(height),
        }

    # Respaldo con opencv
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("No se pudo abrir el video con OpenCV")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("No se pudo decodificar ningún frame")
    height, width = frame.shape[0], frame.shape[1]
    if fps is None or fps <= 0 or frame_count is None or frame_count <= 0:
        raise RuntimeError(f"Metadatos inválidos (fps={fps}, frames={frame_count})")
    duration_sec = frame_count / fps
    return {
        "fps": float(fps),
        "duration_sec": float(duration_sec),
        "width": int(width),
        "height": int(height),
    }


# --- Reporte y main ----------------------------------------------------------


def print_counts(entries):
    print("\n" + "=" * 70)
    print("CONTEO DE VIDEOS POR SPLIT Y CLASE")
    print("=" * 70)
    counts = Counter((e["split"], e["label"]) for e in entries)
    splits = sorted({e["split"] for e in entries})
    labels = sorted({e["label"] for e in entries})

    for split in splits:
        split_total = 0
        print(f"\n{split}:")
        for label in labels:
            n = counts.get((split, label), 0)
            split_total += n
            print(f"  {label:15s}: {n}")
        print(f"  {'TOTAL':15s}: {split_total}")

    print(f"\nTOTAL GENERAL: {len(entries)} videos encontrados en disco.")


def build_manifest_and_detect_corrupt(entries, manifest_path: Path, corrupt_path: Path):
    print("\n" + "=" * 70)
    print("LEYENDO METADATOS DE TODOS LOS VIDEOS (para el manifiesto)")
    print("=" * 70)

    valid_rows = []
    corrupt = []

    for entry in tqdm(entries, desc="Procesando videos"):
        path = entry["path"]
        try:
            meta = read_metadata_lightweight(path)
            valid_rows.append(
                {
                    "path": str(path),
                    "label": entry["label"],
                    "split": entry["split"],
                    "duration_sec": round(meta["duration_sec"], 3),
                    "fps": round(meta["fps"], 3),
                }
            )
        except Exception as e:
            corrupt.append((str(path), str(e)))

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "label", "split", "duration_sec", "fps"]
        )
        writer.writeheader()
        writer.writerows(valid_rows)
    print(f"\n✅ Manifiesto escrito en: {manifest_path} ({len(valid_rows)} filas)")

    with open(corrupt_path, "w", encoding="utf-8") as f:
        if corrupt:
            for path, reason in corrupt:
                f.write(f"{path}\t{reason}\n")
        else:
            f.write("# No se encontraron videos corruptos/ilegibles.\n")

    if corrupt:
        print(
            f"⚠️  {len(corrupt)} videos corruptos/ilegibles. Detalle en: {corrupt_path}"
        )
    else:
        print(
            f"✅ No se encontraron videos corruptos. ({corrupt_path} creado vacío/informativo)"
        )

    return valid_rows, corrupt


def report_sample(valid_rows, sample_size, seed):
    print("\n" + "=" * 70)
    print(
        f"MUESTRA ALEATORIA DE HASTA {sample_size} VIDEOS (duración, FPS, resolución)"
    )
    print("=" * 70)

    if not valid_rows:
        print("No hay videos válidos para muestrear.")
        return

    rng = random.Random(seed)
    n = min(sample_size, len(valid_rows))
    sample_rows = rng.sample(valid_rows, n)

    durations, fps_values, resolutions = [], [], []
    failed_in_sample = []

    for row in tqdm(sample_rows, desc="Muestreando (decodificando 1 frame c/u)"):
        path = Path(row["path"])
        try:
            meta = read_metadata_full(path)
            durations.append(meta["duration_sec"])
            fps_values.append(meta["fps"])
            resolutions.append((meta["width"], meta["height"]))
        except Exception as e:
            failed_in_sample.append((str(path), str(e)))

    print(f"\nVideos muestreados correctamente: {len(durations)}/{n}")
    if failed_in_sample:
        print(
            f"⚠️  {len(failed_in_sample)} fallaron al decodificar el frame de muestra "
            f"(no estaban en videos_corruptos.txt porque sus metadatos ligeros sí eran válidos; "
            f"revisa manualmente si esto se repite mucho)."
        )
        for path, reason in failed_in_sample:
            print(f"   - {path}: {reason}")

    if durations:
        avg_duration = sum(durations) / len(durations)
        avg_fps = sum(fps_values) / len(fps_values)
        res_counts = Counter(resolutions)
        most_common_res, freq = res_counts.most_common(1)[0]

        print(
            f"\nDuración promedio: {avg_duration:.2f} s "
            f"(min={min(durations):.2f}, max={max(durations):.2f})"
        )
        print(
            f"FPS promedio:      {avg_fps:.2f} "
            f"(min={min(fps_values):.2f}, max={max(fps_values):.2f})"
        )
        print(
            f"Resolución más común: {most_common_res[0]}x{most_common_res[1]} "
            f"({freq}/{len(durations)} videos de la muestra)"
        )
        if len(res_counts) > 1:
            print("Otras resoluciones encontradas en la muestra:")
            for (w, h), c in res_counts.most_common():
                if (w, h) != most_common_res:
                    print(f"   - {w}x{h}: {c} video(s)")


def main():
    parser = argparse.ArgumentParser(
        description="Explora el dataset RWF-2000 y genera el manifiesto."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="./datasets/RWF-2000",
        help="Ruta a la carpeta raíz del dataset (default: ./datasets/RWF-2000)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20,
        help="Tamaño de la muestra para el reporte de duración/FPS/resolución (default: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para la muestra (default: 42, para reproducibilidad)",
    )
    parser.add_argument(
        "--manifest-out",
        type=str,
        default="dataset_manifest.csv",
        help="Ruta de salida del manifiesto CSV",
    )
    parser.add_argument(
        "--corrupt-out",
        type=str,
        default="videos_corruptos.txt",
        help="Ruta de salida del listado de videos corruptos",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    manifest_path = Path(args.manifest_out).resolve()
    corrupt_path = Path(args.corrupt_out).resolve()

    print(f"Dataset root: {dataset_root}")
    if HAS_DECORD:
        print("Lector de video (muestra completa): decord")
    else:
        print("Lector de video (muestra completa): opencv (decord no instalado)")

    if not dataset_root.exists():
        print(f"\n❌ ERROR: la ruta {dataset_root} no existe.")
        print("Ejecuta primero download_dataset.py o revisa INSTRUCCIONES_DESCARGA.md")
        return

    entries = discover_videos(dataset_root)
    if not entries:
        print(
            "\n❌ No se encontraron videos con la estructura esperada "
            "(split/clase, p.ej. train/Fight)."
        )
        print(
            "Revisa INSTRUCCIONES_DESCARGA.md y la sección de estructura de carpetas."
        )
        return

    print_counts(entries)
    valid_rows, corrupt = build_manifest_and_detect_corrupt(
        entries, manifest_path, corrupt_path
    )
    report_sample(valid_rows, args.sample_size, args.seed)

    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    print(f"Videos encontrados en disco:  {len(entries)}")
    print(f"Videos válidos (en manifiesto): {len(valid_rows)}")
    print(f"Videos corruptos/ilegibles:     {len(corrupt)}")
    print(f"\nArchivos generados:")
    print(f"  - {manifest_path}")
    print(f"  - {corrupt_path}")


if __name__ == "__main__":
    main()
