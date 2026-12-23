"""
check_dataloader.py
===================
Etapa 2 - Prueba rápida del Dataset y DataLoader de PyTorch.

Instancia ViolenceVideoDataset (split="train" por defecto, para probar
también que las augmentaciones no rompen el pipeline), arma un DataLoader
con batch_size=2, itera 3 batches e imprime:
  - shape de pixel_values
  - shape de labels
  - tiempo que tarda en obtener cada batch

No entrena ni carga el modelo VideoMAE: solo valida que el Dataset entrega
tensores con la forma correcta para alimentar al modelo en una etapa futura.

Uso:
    python src/check_dataloader.py --manifest data/dataset_manifest.csv --split train
"""

import argparse
import time

from torch.utils.data import DataLoader

from video_dataset import ViolenceVideoDataset, collate_skip_none


def main():
    parser = argparse.ArgumentParser(
        description="Prueba ViolenceVideoDataset + DataLoader."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/dataset_manifest.csv",
        help="Ruta al manifiesto CSV generado en la Etapa 1.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Split a probar (default: train, para incluir augmentaciones).",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--num-batches",
        type=int,
        default=3,
        help="Cuántos batches iterar (default: 3).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Workers del DataLoader (default: 0, más fácil de depurar).",
    )
    args = parser.parse_args()

    print(
        f"Cargando ViolenceVideoDataset (split='{args.split}') desde {args.manifest} ..."
    )
    t0 = time.perf_counter()
    dataset = ViolenceVideoDataset(manifest_path=args.manifest, split=args.split)
    t1 = time.perf_counter()
    print(
        f"Dataset listo: {len(dataset)} muestras. (init tardó {t1 - t0:.2f}s, "
        f"incluye descarga/carga del VideoMAEImageProcessor si es la primera vez)"
    )
    print(f"Augmentaciones activas: {dataset.augment}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(args.split == "train"),
        num_workers=args.num_workers,
        collate_fn=collate_skip_none,
    )

    print(
        f"\nIterando {args.num_batches} batch(es) de tamaño {args.batch_size} "
        f"(num_workers={args.num_workers}) ...\n"
    )

    loader_iter = iter(loader)
    for batch_idx in range(args.num_batches):
        t_start = time.perf_counter()
        try:
            pixel_values, labels = next(loader_iter)
        except StopIteration:
            print(
                f"El dataset tiene menos batches de los pedidos "
                f"(se detuvo en el batch {batch_idx})."
            )
            break
        t_end = time.perf_counter()

        print(f"Batch {batch_idx + 1}:")
        print(
            f"  pixel_values.shape = {tuple(pixel_values.shape)}  dtype={pixel_values.dtype}"
        )
        print(
            f"  labels.shape        = {tuple(labels.shape)}  valores={labels.tolist()}"
        )
        print(f"  tiempo de carga      = {t_end - t_start:.3f} s")
        print()

    print("Listo. Si las shapes son (batch, 16, 3, 224, 224) para pixel_values")
    print("y (batch,) para labels, el pipeline de Etapa 2 está funcionando bien.")


if __name__ == "__main__":
    main()
