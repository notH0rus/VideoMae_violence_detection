"""Análisis externo pareado con intervalos por fuente y exposición previa explícita."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_rwf import load_predictions, analyze
from experiment_utils import file_sha256, write_json
from external_validation import verify_freeze


def weighted_metrics(labels,predictions,probabilities,weights):
    total=weights.sum()
    accuracy=float(np.dot(weights,labels==predictions)/total)
    tp=float(weights[(labels==1)&(predictions==1)].sum())
    fp=float(weights[(labels==0)&(predictions==1)].sum())
    fn=float(weights[(labels==1)&(predictions==0)].sum())
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    if weights[labels==0].sum() and weights[labels==1].sum():
        auc=float(roc_auc_score(labels,probabilities,sample_weight=weights))
    else:auc=np.nan
    return np.array([accuracy,f1,auc])


def grouped_intervals(t0,t1,groups,n_resamples=10000,seed=42):
    keys=sorted(t0)
    if set(groups)!=set(keys):raise ValueError('Grupos de fuente incompletos o con muestras ajenas.')
    if set(t0)!=set(t1):raise ValueError('Muestras distintas.')
    _,inverse=np.unique([groups[k] for k in keys],return_inverse=True)
    n_units=int(inverse.max()+1)
    labels=np.array([t0[k]['label'] for k in keys])
    predictions=[np.array([records[k]['prediction'] for k in keys]) for records in [t0,t1]]
    probabilities=[np.array([records[k]['probability'] for k in keys]) for records in [t0,t1]]
    rng=np.random.default_rng(seed);samples=np.full((n_resamples,3,3),np.nan)
    if n_units>=2:
        for i in range(n_resamples):
            counts=np.bincount(rng.integers(n_units,size=n_units),minlength=n_units)
            weights=counts[inverse]
            a,b=[weighted_metrics(labels,p,prob,weights) for p,prob in zip(predictions,probabilities)]
            samples[i]=np.stack([a,b,b-a])
    result={}
    for treatment_index,treatment in enumerate(['T0','T1','difference_T1_minus_T0']):
        result[treatment]={}
        for metric_index,metric in enumerate(['accuracy','f1','roc_auc']):
            values=samples[:,treatment_index,metric_index]
            values=values[np.isfinite(values)]
            bounds=np.quantile(values,[.025,.975]).tolist() if len(values)>=.95*n_resamples else None
            result[treatment][metric]={'ci95':bounds,'n_valid':len(values),'n_invalid':n_resamples-len(values)}
    return {'n_units':n_units,'n_resamples':n_resamples,'seed':seed,'method':'paired source cluster percentile bootstrap',
            'weighting':'per clip; se remuestrean grupos completos, no medias de grupo','intervals':result}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args();root=args.run_dir
    outputs=[root/n for n in ['analysis_external.json','comparacion_pareada.csv','errores_T1.csv','roc_T0_T1.png']]
    if any(p.exists() for p in outputs):raise FileExistsError('El análisis externo ya existe o quedó incompleto.')
    freeze=verify_freeze(root/'freeze.json')
    results=[json.loads((root/f'resultados_{name}_rlvs.json').read_text()) for name in ['T0','T1']]
    for name,result in zip(['T0','T1'],results):
        if result['freeze_sha256']!=file_sha256(root/'freeze.json') or result['evaluation_role']!='external_exploratory':
            raise ValueError('Resultados no asociados a este cierre externo.')
        if result['n_discarded']!=0 or result['n_samples']!=freeze['n_samples']:
            raise ValueError('Cobertura incompleta.')
        if result['load_info']['checkpoint_sha256']!=freeze['artifacts_sha256'][freeze['models'][name]]:
            raise ValueError('Checkpoint incorrecto.')
    if results[0]['data_info']!=results[1]['data_info'] or results[0]['device']!=results[1]['device'] or results[0]['fp16_autocast']!=results[1]['fp16_autocast']:
        raise ValueError('Datos o precisión distintos entre tratamientos.')
    t0,t1=[load_predictions(root/f'predicciones_{name}_rlvs.csv') for name in ['T0','T1']]
    manifest={r['path']:int(r['label']=='violence') for r in csv.DictReader(Path(freeze['manifest_path']).open())}
    for predictions in [t0,t1]:
        if {k:r['label'] for k,r in predictions.items()}!=manifest:
            raise ValueError('Las predicciones no corresponden al manifiesto cerrado.')
    records=list(csv.DictReader((root/'grupos_fuente.csv').open()))
    if len(records)!=len({r['path'] for r in records}):raise ValueError('Grupos repetidos')
    groups={r['path']:r['source_group'] for r in records}
    result,pairs,errors=analyze(t0,t1)
    result['mcnemar']['interpretation']='Nominal exploratorio externo; exposición previa a RLVS y fuentes incompletas.'
    result['evaluation_role']='external_exploratory'
    result['metrics']={name:{key:r[key] for key in ['accuracy','balanced_accuracy','precision','recall','f1_score','fpr','fnr','confusion_matrix']}
                       for name,r in zip(['T0','T1'],results)}
    result['differences']={key:results[1][key]-results[0][key] for key in ['accuracy','precision','recall','f1_score','fpr','fnr']}
    prevalence=sum(manifest.values())/len(manifest)
    result['descriptive_constant_reference']={'majority_class_accuracy':max(prevalence,1-prevalence),
          'always_violence_f1':2*prevalence/(1+prevalence),
          'note':'Referencias descriptivas por desbalance; no son modelos entrenados ni contrastes adicionales.'}
    result['bootstrap']=grouped_intervals(t0,t1,groups)
    result['source_groups_complete']=all(r['source_status']=='known' for r in records)
    result['limitations']=['RLVS tuvo exposición histórica. No es confirmación independiente.',
                          'La agrupación por fuente es incompleta. Los intervalos son condicionales.',
                          'El conjunto fue filtrado conservadoramente, con posibles falsos positivos de deduplicación.',
                          'T0 usa una cabeza aleatoria: la diferencia combina entrenamiento de cabeza y ajuste del encoder.']
    result['provenance']={'freeze_sha256':file_sha256(root/'freeze.json'),
                          'analysis_script_sha256':file_sha256(__file__),
                          'prediction_sha256':{name:file_sha256(root/f'predicciones_{name}_rlvs.csv') for name in ['T0','T1']}}
    for path,header,rows in [(outputs[1],['path','label','prediction_T0','prediction_T1','correct_T0','correct_T1'],pairs),
                             (outputs[2],['path','error_type','label','prediction','probability_violence','confidence_predicted_class'],errors)]:
        with path.open('x',newline='') as stream:
            w=csv.writer(stream);w.writerow(header);w.writerows(rows)
    fig,ax=plt.subplots(figsize=(6,5))
    for name,records in [('T0',t0),('T1',t1)]:
        vals=list(records.values());fpr,tpr,_=roc_curve([r['label'] for r in vals],[r['probability'] for r in vals])
        ax.plot(fpr,tpr,label=f"{name}: AUC {result['roc_auc'][name]:.4f}")
    ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='FPR',ylabel='Recall',title='ROC en RLVS externo exploratorio')
    ax.legend();fig.tight_layout();fig.savefig(outputs[3],dpi=160);plt.close(fig)
    write_json(outputs[0],result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
