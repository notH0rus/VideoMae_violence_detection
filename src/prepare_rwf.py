"""Depura duplicados exactos de RWF sin modificar videos ni manifiesto original."""
import argparse
import csv
import json
from pathlib import Path
from experiment_utils import file_sha256, inspect_manifest


def prepare(source, output):
    source, output = Path(source), Path(output)
    exclusions_path = output.with_suffix('.exclusions.csv')
    audit_path = output.with_suffix('.audit.json')
    if any(p.exists() for p in (output, exclusions_path, audit_path)):
        raise FileExistsError('Elige una salida nueva para conservar la auditoría previa.')
    with source.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if any(r['split'] not in ('train','val') for r in rows):
        raise ValueError('Se esperaba exclusivamente RWF train/val.')
    # Se conservan las muestras de entrenamiento antes que las de validación.
    rows.sort(key=lambda r: (r['split'] != 'train', r['path']))
    seen, kept, excluded = {}, [], []
    for index, row in enumerate(rows, 1):
        digest = file_sha256(row['path'])
        if digest in seen:
            original = seen[digest]
            if original['label'] != row['label']:
                raise ValueError(f"Duplicado con etiquetas contradictorias: {original['path']} / {row['path']}")
            excluded.append({**row, 'sha256':digest, 'retained_path':original['path'],
                             'retained_split':original['split']})
        else:
            seen[digest] = row
            kept.append(row)
        if index % 200 == 0:
            print(f'[audit] {index}/{len(rows)}', flush=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(kept)
    with exclusions_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+['sha256','retained_path','retained_split'])
        writer.writeheader(); writer.writerows(excluded)
    info = inspect_manifest(output, ['train','val'])
    info['exact_content_checked'] = True
    info.update(source_manifest_sha256=file_sha256(source), excluded_exact_duplicates=len(excluded),
                limitation='No descarta recodificaciones ni recortes de una misma fuente.')
    audit_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='dataset_manifest.csv')
    parser.add_argument('--output', default='dataset_manifest_rwf_clean.csv')
    args = parser.parse_args()
    prepare(args.source, args.output)
