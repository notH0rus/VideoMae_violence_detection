"""Comparación prospectiva de aprendizaje con cabeza sola frente a ajuste parcial.

No emplea RLVS. El protocolo y el código quedan identificados antes de entrenar.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from experiment_utils import file_sha256, inspect_manifest, write_json, state_dict_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='runs/convergence_v1')
    parser.add_argument('--manifest', default='dataset_manifest_rwf_clean.csv')
    parser.add_argument('--processor-path', default='runs/rwf_final_20261106T034838970246Z/checkpoints/best_model_hf')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46, 47])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = Path(args.output_dir).resolve()
    protocol = {
        'role': 'Comparación exploratoria de aprendizaje; criterio elegido con conocimiento del historial RWF anterior.',
        'manifest': str(Path(args.manifest).resolve()),
        'data_info': inspect_manifest(args.manifest, ['train', 'val'], check_content=True),
        'seeds': args.seeds, 'epochs': 15, 'criterion_val_loss': .30, 'consecutive_epochs': 2,
        'primary_endpoint': 'Época de confirmación del criterio; restringida a 15 si no se alcanza. Censura indicada por separado.',
        'primary_test': 'Prueba de signos exacta bilateral entre semillas pareadas, sin empates, alfa nominal 0.05.',
        'secondary_endpoints': ['pasos y segundos hasta el criterio o fin del presupuesto', 'área media de pérdida de validación', 'mejor pérdida'],
        'training_modes': ['classifier_only', 'partial'],
        'processor_path': str(Path(args.processor_path).resolve()),
        'processor_sha256': file_sha256(Path(args.processor_path)/'preprocessor_config.json'),
        'model_revision': '488eb9a0565f257b32866000305c8178965eb9f64b',
        'configuration': {'batch_size': 2, 'gradient_accumulation_steps': 8, 'lr': 1e-5,
                          'weight_decay': .05, 'warmup_ratio': .2, 'freeze_layers': 10, 'num_workers': 2},
        'code_sha256': {name: file_sha256(root/name) for name in ['train.py', 'video_dataset.py',
                            'experiment_utils.py', 'run_convergence.py', 'analyze_convergence.py']},
    }
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        raise ValueError('Se requieren semillas distintas y al menos dos pares.')
    plan = out/'protocol.json'
    if not plan.exists():
        out.mkdir(parents=True, exist_ok=False)
        write_json(plan, protocol)
    elif json.loads(plan.read_text()) != protocol:
        raise ValueError('El protocolo/código cambió. Conserva esta ejecución y crea una versión nueva.')
    if not args.execute:
        print(f'Protocolo preparado: {plan}. Usa --execute para entrenar.')
        return
    import torch
    import numpy as np
    from train import build_model
    if not torch.cuda.is_available():
        raise RuntimeError('Se requiere GPU CUDA para esta comparación completa.')
    for index, seed in enumerate(args.seeds):
        initial_dir = out/f'initial_seed_{seed}'
        initial = initial_dir/'initial_model.pt'
        if not initial.exists():
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model, freeze = build_model('MCG-NJU/videomae-base-finetuned-kinetics', 10, None, False,
                                         revision=protocol['model_revision'])
            initial_dir.mkdir(exist_ok=False)
            torch.save({'epoch': 0, 'model_state_dict': model.state_dict(), 'seed': seed}, initial)
            write_json(initial_dir/'identity.json', {'sha256': file_sha256(initial),
                       'state_dict_sha256': state_dict_sha256(model.state_dict()), 'seed': seed})
            del model
        modes = ['classifier_only', 'partial'] if index % 2 == 0 else ['partial', 'classifier_only']
        for mode in modes:
            run = out/f'{mode}_seed_{seed}'
            if (run/'completed.json').exists():
                continue
            if run.exists():
                raise RuntimeError(f'Ejecución incompleta: {run}. Conservar y revisar antes de repetir.')
            command = [sys.executable, '-u', str(root/'train.py'), '--manifest_path', protocol['manifest'],
                       '--run_dir', str(run), '--training_mode', mode, '--initial_checkpoint', str(initial),
                       '--seed', str(seed), '--epochs', '15', '--model_revision', protocol['model_revision'],
                       '--processor_path', protocol['processor_path']]
            for key, value in protocol['configuration'].items():
                command.extend(['--'+key, str(value)])
            print(f'Entrenando {mode}, semilla {seed}', flush=True)
            with (out/f'{mode}_seed_{seed}.log').open('x') as stream:
                subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(root/'analyze_convergence.py'), '--run-dir', str(out)], check=True)


if __name__ == '__main__':
    main()
