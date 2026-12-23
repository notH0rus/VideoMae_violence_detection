"""Verifica los pesos y registros de los experimentos terminados sin entrenar de nuevo."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

from experiment_utils import file_sha256, state_dict_sha256, write_json
from external_validation import verify_freeze
from evaluate import compute_metrics
from analyze_rwf import load_predictions


def verify_weights(run,mode):
    initial=torch.load(run/'checkpoints/initial_model.pt',map_location='cpu',weights_only=True)
    best=torch.load(run/'checkpoints/best_model.pt',map_location='cpu',weights_only=True)
    experiment=json.loads((run/'experiment.json').read_text())
    identity=json.loads((run/'initial_identity.json').read_text())
    history=list(csv.DictReader((run/'historial_entrenamiento.csv').open()))
    a,b=initial['model_state_dict'],best['model_state_dict']
    if set(a)!=set(b):raise ValueError('Claves distintas entre estados inicial y final.')
    if initial['epoch']!=0 or initial['run_id']!=best['run_id'] or best['run_id']!=experiment['run_id']:
        raise ValueError('Estados de ejecuciones distintas.')
    if best['data_info']!=initial['data_info'] or best['data_info']!=experiment['data_info']:
        raise ValueError('Datos distintos.')
    if state_dict_sha256(a)!=identity['state_dict_sha256']:
        raise ValueError('Los tensores iniciales cambiaron.')
    changed=[k for k in a if not torch.equal(a[k],b[k])]
    if mode=='classifier_only':
        allowed=['classifier.']
    else:
        allowed=['videomae.encoder.layer.10.','videomae.encoder.layer.11.','fc_norm.','classifier.']
    unexpected=[k for k in changed if not any(k.startswith(prefix) for prefix in allowed)]
    if unexpected or any(not any(k.startswith(prefix) for k in changed) for prefix in allowed):
        raise ValueError(f'Congelamiento o actualización incorrectos: {unexpected}')
    selected=min(history,key=lambda r:float(r['val_loss']))
    if int(selected['epoch'])!=best['epoch'] or float(selected['val_loss'])!=best['val_loss']:
        raise ValueError('El checkpoint no coincide con el mínimo del historial.')
    hf=load_file(run/'checkpoints/best_model_hf/model.safetensors',device='cpu')
    if set(hf)!=set(b) or any(not torch.equal(hf[k],b[k]) for k in b):
        raise ValueError('La exportación HF no coincide con los pesos crudos.')
    return {'mode':mode,'run_id':best['run_id'],'epoch':best['epoch'],
            'initial_state_sha256':identity['state_dict_sha256'],
            'best_checkpoint_sha256':file_sha256(run/'checkpoints/best_model.pt'),
            'n_changed_tensors':len(changed),'frozen_tensors_unchanged':True,
            'all_intended_modules_updated':True,'hf_equals_raw':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--convergence',type=Path,default=Path('runs/convergence_v1'))
    p.add_argument('--external',type=Path,default=Path('runs/rlvs_external_v3'))
    args=p.parse_args();torch.set_num_threads(2)
    analysis=json.loads((args.convergence/'analysis.json').read_text())
    protocol=json.loads((args.convergence/'protocol.json').read_text())
    for name,digest in protocol['code_sha256'].items():
        if file_sha256(Path(__file__).resolve().parent/name)!=digest:
            raise ValueError(f'Código distinto del protocolo de aprendizaje: {name}')
    checks=[]
    for record in analysis['records']:
        run=args.convergence/f"{record['mode']}_seed_{record['seed']}"
        checks.append({'seed':record['seed'],**verify_weights(run,record['mode'])})
    for seed in {r['seed'] for r in checks}:
        if len({r['initial_state_sha256'] for r in checks if r['seed']==seed})!=1:
            raise ValueError('No se compartió el punto inicial de la pareja.')
    freeze=verify_freeze(args.external/'freeze.json');external_checks={}
    for name in ['T0','T1']:
        predictions=load_predictions(args.external/f'predicciones_{name}_rlvs.csv')
        values=list(predictions.values())
        metrics=compute_metrics(np.array([r['label'] for r in values]),np.array([r['prediction'] for r in values]))
        saved=json.loads((args.external/f'resultados_{name}_rlvs.json').read_text())
        if any(metrics[k]!=saved[k] for k in metrics):raise ValueError('Métricas no reproducidas desde CSV.')
        auc=float(roc_auc_score([r['label'] for r in values],[r['probability'] for r in values]))
        reported=json.loads((args.external/'analysis_external.json').read_text())
        if auc!=reported['roc_auc'][name]:raise ValueError('AUC no reproducido.')
        external_checks[name]={'n_samples':metrics['n_samples'],'metrics_reproduced_from_csv':True,
                               'auc_reproduced_from_csv':True}
    result={'convergence_checks':checks,'external_checks':external_checks,
            'external_n_samples':freeze['n_samples'],'script_sha256':file_sha256(__file__),
            'note':'Verificación posterior de registros y pesos; no constituye una nueva prueba de hipótesis.'}
    write_json(args.convergence/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
