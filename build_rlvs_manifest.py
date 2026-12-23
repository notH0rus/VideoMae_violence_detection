"""
build_rlvs_manifest.py
======================
Herramienta histórica de exploración. Para la evaluación de la tesis utilizar
audit_rlvs.py y run_external.py: este script no cierra la auditoría de fuentes.

Genera un manifiesto (mismo formato que dataset_manifest.csv) para el dataset
Real Life Violence Situations (RLVS) de Kaggle, y EXCLUYE los videos que parecen
duplicados de algun video de tu manifiesto de entrenamiento (RWF-2000), porque
ambos datasets salen en parte de YouTube y puede haber fuga de datos.

Deteccion de duplicados: hash perceptual (dHash 64 bits) de 3 frames por video
(25%, 50%, 75%). Un video de RLVS se marca como duplicado si al menos 2 de sus 3
frames tienen un hash a distancia de Hamming <= --hash_thresh de algun frame
hash de los videos de referencia. Detecta el MISMO video re-codificado o
reescalado; NO detecta otro recorte distinto de la misma fuente original.

Uso:
    python build_rlvs_manifest.py \
        --root "/ruta/Real Life Violence Dataset" \
        --ref_manifest dataset_manifest.csv \
        --out rlvs_manifest.csv

Luego:
    python evaluate.py --model_path checkpoints/best_model.pt \
        --manifest_path rlvs_manifest.csv --split rlvs_test --output_prefix T1_rlvs

La etiqueta se deduce del nombre de la carpeta padre: "Violence" -> violence,
"NonViolence" -> non_violence (ignora mayusculas, espacios y guiones).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from decord import VideoReader
except ImportError as e:
    raise ImportError("Se necesita 'decord' (ya esta en tu requirements.txt).") from e

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
POSITIONS = (0.25, 0.5, 0.75)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def norm(name: str) -> str:
    return name.lower().replace(" ", "").replace("-", "").replace("_", "")


def label_from_parent(path: Path):
    n = norm(path.parent.name)
    if n == "violence":
        return "violence"
    if n in ("nonviolence", "nonviolent"):
        return "non_violence"
    return None


def dhash(frame: np.ndarray) -> np.uint64:
    g = Image.fromarray(frame).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).astype(np.uint8).flatten()  # 64 bits
    return np.packbits(bits).view(np.uint64)[0]


def video_info(path: str):
    """Devuelve (hashes[uint64 x3], fps, duration_sec) o lanza excepcion."""
    vr = VideoReader(path)
    n = len(vr)
    if n == 0:
        raise RuntimeError("video sin frames")
    idx = sorted({int(p * (n - 1)) for p in POSITIONS})
    frames = vr.get_batch(idx).asnumpy()
    hashes = np.array([dhash(f) for f in frames], dtype=np.uint64)
    fps = float(vr.get_avg_fps()) or 30.0
    return hashes, fps, n / fps


def min_dist(query: np.ndarray, ref: np.ndarray, chunk: int = 256):
    """Para cada hash en `query`: (distancia de Hamming minima, indice del mejor match en `ref`)."""
    dist = np.empty(len(query), dtype=np.int32)
    arg = np.empty(len(query), dtype=np.int64)
    for s in range(0, len(query), chunk):
        x = query[s : s + chunk, None] ^ ref[None, :]
        bits = POPCOUNT[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=-1)
        arg[s : s + chunk] = bits.argmin(axis=1)
        dist[s : s + chunk] = bits.min(axis=1)
    return dist, arg


def middle_frame(path: str) -> np.ndarray:
    vr = VideoReader(path)
    return vr[len(vr) // 2].asnumpy()


def save_pair(a_path: str, b_path: str, out_file: Path, h: int = 240):
    """Guarda una imagen con el frame central de ambos videos, lado a lado."""
    ims = []
    for p in (a_path, b_path):
        im = Image.fromarray(middle_frame(p))
        ims.append(im.resize((max(1, int(im.width * h / im.height)), h)))
    canvas = Image.new("RGB", (sum(i.width for i in ims), h))
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.save(out_file, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", required=True, help="Carpeta que contiene Violence/ y NonViolence/"
    )
    ap.add_argument(
        "--ref_manifest",
        default="dataset_manifest.csv",
        help="Manifiesto de entrenamiento (RWF-2000), todos sus splits",
    )
    ap.add_argument("--out", default="rlvs_manifest.csv")
    ap.add_argument("--split_name", default="rlvs_test")
    ap.add_argument(
        "--hash_thresh",
        type=int,
        default=6,
        help="Distancia de Hamming maxima para considerar frames iguales (0-64)",
    )
    ap.add_argument(
        "--save_pairs",
        default=None,
        help="Carpeta donde guardar imagenes RLVS|RWF de cada posible duplicado",
    )
    ap.add_argument(
        "--no_dedup",
        action="store_true",
        help="No comparar contra el manifiesto de referencia",
    )
    args = ap.parse_args()

    # --- 1) hashes de referencia (RWF-2000) ---
    ref_hashes = None
    ref_owner = None
    if not args.no_dedup:
        with open(args.ref_manifest, "r", newline="", encoding="utf-8") as f:
            ref_paths = [r["path"] for r in csv.DictReader(f)]
        hs, owners = [], []
        for i, p in enumerate(ref_paths, 1):
            try:
                h = video_info(p)[0]
                hs.append(h)
                owners.extend([p] * len(h))
            except Exception as e:
                print(f"[ref] saltado {p}: {e}")
            if i % 200 == 0:
                print(f"[ref] {i}/{len(ref_paths)}")
        ref_hashes = np.concatenate(hs)
        ref_owner = np.array(owners)
        print(f"[ref] {len(ref_paths)} videos, {len(ref_hashes)} hashes")

    # --- 2) recorrer RLVS ---
    videos = sorted(
        p
        for p in Path(args.root).rglob("*")
        if p.suffix.lower() in VIDEO_EXTS and label_from_parent(p) is not None
    )
    print(f"[rlvs] {len(videos)} videos encontrados")

    rows, dups, failed = [], [], []
    for i, p in enumerate(videos, 1):
        label = label_from_parent(p)
        try:
            hashes, fps, dur = video_info(str(p))
        except Exception as e:
            failed.append((str(p), str(e)))
            continue
        if ref_hashes is not None:
            d, a = min_dist(hashes, ref_hashes)
            n_match = int((d <= args.hash_thresh).sum())
            if n_match >= min(2, len(hashes)):
                best = int(d.argmin())
                matched = str(ref_owner[a[best]])
                dups.append(
                    {
                        "path": str(p.resolve()),
                        "label": label,
                        "frames_matched": n_match,
                        "min_dist": int(d.min()),
                        "matched_ref": matched,
                    }
                )
                if args.save_pairs:
                    try:
                        out = Path(args.save_pairs)
                        out.mkdir(parents=True, exist_ok=True)
                        save_pair(
                            str(p), matched, out / f"{int(d.min()):02d}_{p.stem}.jpg"
                        )
                    except Exception as e:
                        print(f"[pairs] no se pudo guardar {p.name}: {e}")
                continue
        rows.append(
            {
                "path": str(p.resolve()),
                "label": label,
                "split": args.split_name,
                "duration_sec": round(dur, 3),
                "fps": round(fps, 3),
            }
        )
        if i % 200 == 0:
            print(f"[rlvs] {i}/{len(videos)}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["path", "label", "split", "duration_sec", "fps"]
        )
        w.writeheader()
        w.writerows(rows)

    dup_path = Path(args.out).with_name("rlvs_duplicates.csv")
    with open(dup_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["path", "label", "frames_matched", "min_dist", "matched_ref"]
        )
        w.writeheader()
        w.writerows(dups)

    n_v = sum(r["label"] == "violence" for r in rows)
    print(
        f"\nManifiesto: {args.out} | usados: {len(rows)} (violence={n_v}, non_violence={len(rows) - n_v})"
    )
    print(f"Posibles duplicados excluidos: {len(dups)} -> {dup_path}")
    print(f"Videos ilegibles: {len(failed)}")
    for p, e in failed[:10]:
        print(f"  {p}: {e}")


if __name__ == "__main__":
    main()
