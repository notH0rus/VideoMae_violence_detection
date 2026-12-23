"""Reproduce estadísticas publicadas desde CSV, sin abrir videos ni cargar pesos.

Esta revisión comprueba los registros publicados, no vuelve a verificar los
contenidos originales del dataset o del modelo. Esa verificación es separada.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from analyze_rwf import load_predictions, analyze
from analyze_external import grouped_intervals
from experiment_utils import file_sha256, write_json


def replay(root):
    published=json.loads((root/'analysis_external.json').read_text())
    freeze=json.loads((root/'freeze.json').read_text())
    if file_sha256(root/'freeze.json')!=published['provenance']['freeze_sha256']:
        raise ValueError('Cierre distinto del publicado.')
    if file_sha256(root/'rlvs_manifest_final.csv')!=freeze['artifacts_sha256'][freeze['manifest_path']]:
        raise ValueError('Manifiesto distinto del publicado.')
    group_hashes=[v for k,v in freeze['artifacts_sha256'].items() if k.endswith('/grupos_fuente.csv')]
    if group_hashes!=[file_sha256(root/'grupos_fuente.csv')]:raise ValueError('Grupos distintos del cierre.')
    predictions={}
    for name in ['T0','T1']:
        path=root/f'predicciones_{name}_rlvs.csv'
        if file_sha256(path)!=published['provenance']['prediction_sha256'][name]:
            raise ValueError('Predicciones distintas de las publicadas.')
        predictions[name]=load_predictions(path)
    manifest={r['path']:int(r['label']=='violence') for r in csv.DictReader((root/'rlvs_manifest_final.csv').open())}
    for records in predictions.values():
        if {k:r['label'] for k,r in records.items()}!=manifest:raise ValueError('Etiquetas o muestras diferentes.')
    result,_,_=analyze(predictions['T0'],predictions['T1'])
    result['mcnemar']['interpretation']='Reproducción del contraste externo nominal exploratorio desde CSV.'
    result['metrics']={}
    for name,records in predictions.items():
        values=list(records.values());labels=[v['label'] for v in values];predicted=[v['prediction'] for v in values]
        tn,fp,fn,tp=confusion_matrix(labels,predicted,labels=[0,1]).ravel()
        recall=float(recall_score(labels,predicted,zero_division=0));fpr=float(fp/(fp+tn))
        metrics={'accuracy':float(accuracy_score(labels,predicted)),
                 'balanced_accuracy':float((recall+1-fpr)/2),
                 'precision':float(precision_score(labels,predicted,zero_division=0)),
                 'recall':recall,'f1_score':float(f1_score(labels,predicted,zero_division=0)),
                 'fpr':fpr,'fnr':float(fn/(fn+tp)),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]]}
        for key,value in metrics.items():
            original=published['metrics'][name][key]
            if key=='confusion_matrix':equal=value==original
            else:equal=abs(value-original)<=1e-12
            if not equal:raise ValueError(f'Métrica no reproducida: {name} {key}')
        result['metrics'][name]=metrics
        if result['roc_auc'][name]!=published['roc_auc'][name]:raise ValueError('AUC no reproducido.')
    if result['paired_table']!=published['paired_table'] or result['mcnemar']['pvalue']!=published['mcnemar']['pvalue']:
        raise ValueError('Comparación pareada no reproducida.')
    groups={r['path']:r['source_group'] for r in csv.DictReader((root/'grupos_fuente.csv').open())}
    result['bootstrap']=grouped_intervals(predictions['T0'],predictions['T1'],groups)
    result['point_metrics_match_published']=True
    result['conditional_intervals_match_published']=result['bootstrap']==published['bootstrap']
    result['review_scope']='CSV y metadatos únicamente; no verifica videos ni pesos ausentes del repositorio.'
    result['limitations']=published['limitations']
    result['script_sha256']=file_sha256(__file__)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=Path('runs/rlvs_external_v3'))
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    result=replay(args.run_dir);write_json(args.output_dir/'review.json',result)
    print(json.dumps({'n_samples':result['n_samples'],
          'point_metrics_match_published':result['point_metrics_match_published'],
          'conditional_intervals_match_published':result['conditional_intervals_match_published']},indent=2))


if __name__=='__main__':main()
