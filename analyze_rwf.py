"""Análisis posterior reproducible de predicciones pareadas T0/T1."""
import argparse
import csv
import importlib.metadata
import json
import math
import platform
from pathlib import Path
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve
from experiment_utils import file_sha256


def load_predictions(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    records = {}
    for row in rows:
        key = row['path']
        if key in records:
            raise ValueError(f'Muestra repetida: {key}')
        label, prediction = int(row['label']), int(row['prediction'])
        probability = float(row['probability_violence'])
        if label not in (0, 1) or prediction not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f'Predicción inválida: {row}')
        if probability != .5 and prediction != int(probability > .5):
            raise ValueError(f'Probabilidad incompatible con argmax: {key}')
        records[key] = {'label': label, 'prediction': prediction, 'probability': probability}
    if not records or {r['label'] for r in records.values()} != {0, 1}:
        raise ValueError('Se requieren muestras de ambas clases.')
    return records


def analyze(t0, t1):
    if set(t0) != set(t1):
        raise ValueError('T0 y T1 deben contener exactamente las mismas rutas.')
    table = [[0, 0], [0, 0]]
    pairs, errors = [], []
    keys = sorted(t0)
    for key in keys:
        a, b = t0[key], t1[key]
        if a['label'] != b['label']:
            raise ValueError(f'Etiquetas diferentes: {key}')
        wrong0, wrong1 = int(a['label'] != a['prediction']), int(b['label'] != b['prediction'])
        table[wrong0][wrong1] += 1
        pairs.append([key, a['label'], a['prediction'], b['prediction'], 1-wrong0, 1-wrong1])
        if wrong1:
            confidence = b['probability'] if b['prediction'] == 1 else 1-b['probability']
            errors.append([key, 'FP' if b['prediction'] == 1 else 'FN', b['label'], b['prediction'], b['probability'], confidence])
    discordant = table[0][1] + table[1][0]
    pvalue = float(binomtest(table[0][1], discordant, .5, alternative='two-sided').pvalue) if discordant else 1.0
    result = {'n_samples': len(keys), 'roc_auc': {},
              'paired_table': {'rows': ['T0 acierta', 'T0 falla'], 'columns': ['T1 acierta', 'T1 falla'], 'counts': table},
              'mcnemar': {'method': 'exact bilateral via scipy.stats.binomtest', 'discordant_pairs': discordant,
                          'corrections': table[1][0], 'deteriorations': table[0][1], 'pvalue': pvalue, 'nominal_alpha': .05,
                          'interpretation': 'Exploratorio posterior; selección sobre validación y dependencia entre clips no controlada.'},
              't1_errors': len(errors), 't1_errors_confidence_at_least_0_9': sum(r[-1] >= .9 for r in errors)}
    for name, records in [('T0', t0), ('T1', t1)]:
        result['roc_auc'][name] = float(roc_auc_score([records[k]['label'] for k in keys], [records[k]['probability'] for k in keys]))
    return result, pairs, sorted(errors, key=lambda r: (r[1], -r[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    outputs = [root/n for n in ['analisis_complementario.json', 'comparacion_pareada.csv', 'errores_T1.csv', 'roc_T0_T1.png']]
    if any(p.exists() for p in outputs):
        raise FileExistsError('Los análisis ya existen; conserva los registros o utiliza una copia de la ejecución.')
    inputs = [root/f'predicciones_{name}_rwf_val.csv' for name in ['T0','T1']]
    t0, t1 = [load_predictions(p) for p in inputs]
    result, pairs, errors = analyze(t0, t1)
    result['provenance'] = {'analysis_time_utc': datetime.now(timezone.utc).isoformat(),
                            'script_sha256': file_sha256(__file__),
                            'input_sha256': {p.name: file_sha256(p) for p in inputs},
                            'python': platform.python_version(),
                            'packages': {name: importlib.metadata.version(name) for name in ['scipy','scikit-learn','numpy','matplotlib']},
                            'role': 'Post hoc analysis; not training environment inventory'}
    result['sources'] = ['https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html',
                         'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html',
                         'https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html']
    outputs[0].write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    for target, header, rows in [(outputs[1], ['path','label','prediction_T0','prediction_T1','correct_T0','correct_T1'], pairs),
                                 (outputs[2], ['path','error_type','label','prediction','probability_violence','confidence_predicted_class'], errors)]:
        with target.open('w', newline='', encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow(header); writer.writerows(rows)
    fig, ax=plt.subplots(figsize=(6,5))
    for name, records in [('T0',t0),('T1',t1)]:
        vals=list(records.values())
        fpr,tpr,_=roc_curve([r['label'] for r in vals],[r['probability'] for r in vals])
        ax.plot(fpr,tpr,label=f"{name}: AUC = {result['roc_auc'][name]:.4f}")
    ax.plot([0,1],[0,1],'--',color='gray',linewidth=1)
    ax.set(xlabel='Tasa de falsos positivos',ylabel='Tasa de verdaderos positivos',title='ROC en validación interna RWF')
    ax.legend(loc='lower right'); ax.grid(alpha=.2); fig.tight_layout();fig.savefig(outputs[3],dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
