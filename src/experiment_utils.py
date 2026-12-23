"""Identidad de datos y controles previos a los experimentos."""
import csv
import hashlib
import json
import platform
import importlib.metadata
from datetime import datetime, timezone
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def environment_info():
    packages = {}
    for name in ['torch', 'torchvision', 'transformers', 'decord', 'numpy', 'scipy', 'scikit-learn']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import torch
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
            'platform': platform.platform(), 'packages': packages, 'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def state_dict_sha256(state):
    """Identidad de tensores independiente de metadatos o serialización del checkpoint."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def inspect_manifest(path, splits, check_content=False):
    with open(path, newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    selected = {split: [] for split in splits}
    owners, hashes = {}, {}
    for row in rows:
        split = row['split']
        if split not in selected:
            continue
        video = Path(row['path']).resolve()
        if row['label'] not in ('violence', 'non_violence'):
            raise ValueError(f'Etiqueta inválida: {row}')
        if not video.is_file():
            raise FileNotFoundError(video)
        if str(video) in owners:
            raise ValueError(f'Ruta repetida entre {owners[str(video)]} y {split}: {video}')
        owners[str(video)] = split
        if check_content:
            digest = file_sha256(video)
            if digest in hashes:
                previous_split, previous_video = hashes[digest]
                if previous_split != split:
                    raise ValueError(f'Contenido idéntico entre {previous_split} y {split}: {previous_video}, {video}')
            hashes[digest] = (split, str(video))
        selected[split].append({'path': str(video), 'label': row['label']})
    import json
    result = {'manifest_sha256': file_sha256(path), 'splits': {}}
    for split, samples in selected.items():
        if not samples:
            raise ValueError(f'Split vacío: {split}')
        payload = json.dumps(sorted(samples, key=lambda x: x['path']), sort_keys=True).encode()
        result['splits'][split] = {
            'n_samples': len(samples),
            'samples_sha256': hashlib.sha256(payload).hexdigest(),
            'class_counts': {label: sum(x['label'] == label for x in samples)
                             for label in ('non_violence', 'violence')},
        }
    result['exact_content_checked'] = check_content
    return result
