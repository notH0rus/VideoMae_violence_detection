"""Ejecuta entrenamiento y comparación T0/T1 sobre validación interna RWF."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/dataset_manifest_rwf_clean.csv')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--num_workers', type=int, default=2)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No hay GPU CUDA disponible para el entrenamiento completo.')
    root = Path(__file__).resolve().parent
    project = root.parent
    out = project/'runs'/('rwf_final_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    def run(script, *arguments):
        subprocess.run([sys.executable, '-u', str(root/script), *map(str, arguments)],
                       cwd=project, check=True)
    print(f'Experimento completo: {out}', flush=True)
    run('train.py', '--manifest_path', Path(args.manifest).resolve(), '--run_dir', out,
        '--epochs', args.epochs, '--batch_size', 2, '--gradient_accumulation_steps', 8,
        '--lr', '1e-5', '--weight_decay', '.05', '--freeze_layers', 10,
        '--warmup_ratio', '.2', '--num_workers', args.num_workers)
    for prefix, name in [('T0_rwf_val','initial_model.pt'), ('T1_rwf_val','best_model.pt')]:
        run('evaluate.py', '--model_path', out/'checkpoints'/name,
            '--manifest_path', Path(args.manifest).resolve(), '--split', 'val',
            '--output_dir', out, '--output_prefix', prefix, '--num_workers', args.num_workers,
            '--error_log_path', out/'evaluation_errors.log')
    run('comparar_T0_T1.py', '--t0', out/'resultados_T0_rwf_val.json',
        '--t1', out/'resultados_T1_rwf_val.json', '--output_csv', out/'tabla_comparativa.csv',
        '--output_png', out/'grafico_comparativo.png')
    run('plot_convergencia.py', '--history_csv', out/'historial_entrenamiento.csv',
        '--output', out/'curva_convergencia.png')
    print(f'Completado: {out}. Resultados de validación interna; la evaluación externa tiene un protocolo separado.', flush=True)


if __name__ == '__main__':
    main()
