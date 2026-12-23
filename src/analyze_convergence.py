"""Resume trayectorias completas pareadas sin tratar las épocas como réplicas independientes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment_utils import write_json, file_sha256


def summarize_history(rows, threshold=.30, consecutive=2, budget=15):
    if [int(r['epoch']) for r in rows] != list(range(1, budget+1)):
        raise ValueError('Se requieren todas las épocas en orden y sin duplicados.')
    losses = np.asarray([float(r['val_loss']) for r in rows])
    if not np.isfinite(losses).all():
        raise ValueError('Pérdidas no finitas.')
    reached = next((i+1 for i in range(consecutive-1, budget)
                    if np.all(losses[i-consecutive+1:i+1] <= threshold)), None)
    restricted = reached if reached is not None else budget
    seconds = sum(float(r['tiempo_epoca_seg']) for r in rows[:restricted])
    return {'attained': reached is not None, 'attainment_epoch': reached,
            'restricted_epoch': restricted, 'restricted_epoch_sec': seconds,
            'restricted_completed_steps': int(rows[restricted-1]['completed_optimizer_steps']),
            'mean_val_loss': float(np.trapezoid(losses)/(budget-1)),
            'best_val_loss': float(losses.min()), 'best_epoch': int(losses.argmin()+1)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args=parser.parse_args(); root=args.run_dir
    if (root/'analysis.json').exists():
        raise FileExistsError('El análisis ya existe.')
    protocol=json.loads((root/'protocol.json').read_text())
    records=[]; trajectories={'classifier_only': [], 'partial': []}
    identities={}; provenance={}
    for seed in protocol['seeds']:
        for mode in protocol['training_modes']:
            run=root/f'{mode}_seed_{seed}'
            completed=json.loads((run/'completed.json').read_text())
            if completed['epochs_completed'] != protocol['epochs']:
                raise ValueError('Presupuesto incompleto.')
            identity=json.loads((run/'initial_identity.json').read_text())
            identities[mode]=identity['state_dict_sha256']
            experiment=json.loads((run/'experiment.json').read_text())
            actual=experiment['args']
            for key,value in protocol['configuration'].items():
                if actual[key] != value:
                    raise ValueError(f'Configuración desigual: {key}')
            if actual['seed'] != seed or actual['training_mode'] != mode or actual['dry_run']:
                raise ValueError('Identidad de tratamiento inválida.')
            if experiment['data_info'] != protocol['data_info']:
                raise ValueError('Datos distintos del protocolo.')
            history=run/'historial_entrenamiento.csv'
            rows=list(csv.DictReader(history.open()))
            record={'seed': seed, 'mode': mode, **summarize_history(rows, protocol['criterion_val_loss'],
                        protocol['consecutive_epochs'], protocol['epochs'])}
            records.append(record);provenance[f'{mode}_{seed}']=file_sha256(history)
            trajectories[mode].append([float(r['val_loss']) for r in rows])
        if len(set(identities.values())) != 1:
            raise ValueError('Los tratamientos no empezaron con los mismos tensores.')
    differences=[]
    for seed in protocol['seeds']:
        pair={r['mode']:r for r in records if r['seed']==seed}
        differences.append(pair['classifier_only']['restricted_epoch']-pair['partial']['restricted_epoch'])
    positive=sum(d>0 for d in differences); negative=sum(d<0 for d in differences)
    p=float(binomtest(positive,positive+negative,.5,alternative='two-sided').pvalue) if positive+negative else 1.0
    result={'n_seed_pairs':len(protocol['seeds']), 'primary_differences_head_minus_partial':differences,
            'exact_sign_test':{'positive':positive,'negative':negative,'ties':len(differences)-positive-negative,
                               'pvalue':p,'alpha':.05,'alternative':'two-sided'},
            'interpretation':'Comparación exploratoria condicionada a este presupuesto, hiperparámetros, criterio y datos internos; no prueba convergencia matemática.',
            'records':records,'protocol_sha256':file_sha256(root/'protocol.json'),'history_sha256':provenance}
    with (root/'summary.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    fig,ax=plt.subplots(figsize=(8,5))
    for mode,values in trajectories.items():
        matrix=np.asarray(values)
        for line in matrix:ax.plot(range(1,16),line,alpha=.18)
        ax.plot(range(1,16),matrix.mean(axis=0),label=mode,linewidth=2)
    ax.axhline(protocol['criterion_val_loss'],color='gray',linestyle='--',label='Criterio fijado')
    ax.set(xlabel='Época',ylabel='Pérdida de validación',title='Aprendizaje sobre RWF por tratamiento y semilla')
    ax.legend();fig.tight_layout();fig.savefig(root/'learning_comparison.png',dpi=160);plt.close(fig)
    write_json(root/'analysis.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
