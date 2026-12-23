"""Verificación del cierre de datos y modelos de una evaluación externa."""
import csv
import json
from pathlib import Path

from experiment_utils import file_sha256


def verify_freeze(path, model_path=None, manifest_path=None, processor_path=None):
    freeze=json.loads(Path(path).read_text())
    if freeze['evaluation_role']!='external_exploratory':
        raise ValueError('Rol externo inválido.')
    for filename,digest in freeze['artifacts_sha256'].items():
        if file_sha256(filename)!=digest:
            raise ValueError(f'Archivo modificado después del cierre: {filename}')
    if manifest_path and str(Path(manifest_path).resolve())!=freeze['manifest_path']:
        raise ValueError('Manifiesto distinto del cerrado.')
    if processor_path and str(Path(processor_path).resolve())!=freeze['processor_path']:
        raise ValueError('Procesador distinto del cerrado.')
    if model_path and str(Path(model_path).resolve()) not in freeze['models'].values():
        raise ValueError('Checkpoint distinto del cerrado.')
    rows=list(csv.DictReader(Path(freeze['manifest_path']).open()))
    if len(rows)!=freeze['n_samples'] or len({r['path'] for r in rows})!=len(rows):
        raise ValueError('Conteo o identidad de muestras inválidos.')
    if {r['split'] for r in rows}!={'rlvs_test'}:
        raise ValueError('Split externo inválido.')
    if {r['label'] for r in rows}!={'violence','non_violence'}:
        raise ValueError('Se requieren ambas clases.')
    if {r['path'] for r in rows}!=set(freeze['video_sha256']):
        raise ValueError('Videos distintos de los cerrados.')
    for video,digest in freeze['video_sha256'].items():
        if file_sha256(video)!=digest:
            raise ValueError(f'Video modificado después del cierre: {video}')
    return freeze
