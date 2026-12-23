"""Auditoría ciega conservadora de RLVS antes de producir predicciones.

Las coincidencias perceptuales son sospechas, no duplicados confirmados. Se
excluyen conservadoramente con registro explícito; nunca se miran predicciones.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from decord import VideoReader, cpu

from experiment_utils import file_sha256, write_json

EXTENSIONS={'.avi','.mp4','.mkv','.mov'}
POPCOUNT=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


def path_label(path):
    parent=Path(path).parent.name.lower().replace(' ','').replace('_','').replace('-','')
    return {'violence':'violence','nonviolence':'non_violence'}.get(parent)


def portable_video_id(path):
    return f'{path_label(path)}/{Path(path).name}'


def conflicting_digests(records):
    labels={}
    for record in records:
        labels.setdefault(record['sha256'],set()).add(path_label(record['path']))
    return {digest for digest,values in labels.items() if len(values)>1}


def hash_frame(frame):
    gray=np.asarray(Image.fromarray(frame).convert('L').resize((9,8),Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits((gray[:,1:]>gray[:,:-1]).flatten()).tobytes(),'big')


def inspect_video(path):
    """Decodifica todos los frames en lotes acotados y extrae 16 hashes temporales."""
    try:
        digest=file_sha256(path)
        vr=VideoReader(path,ctx=cpu(0),num_threads=1,width=64,height=64)
        n=len(vr)
        if n<1:raise ValueError('Sin frames')
        indices=sorted(set(np.linspace(0,n-1,16).astype(int).tolist()))
        hashes={}
        for start in range(0,n,64):
            batch=vr.get_batch(list(range(start,min(n,start+64)))).asnumpy()
            for index in indices:
                if start <= index < start+len(batch):hashes[index]=hash_frame(batch[index-start])
        fps=float(vr.get_avg_fps())
        if not np.isfinite(fps) or fps<=0:raise ValueError('FPS inválido')
        original=VideoReader(path,ctx=cpu(0),num_threads=1)
        height,width=original[0].shape[:2]
        # La lectura de los frames de entrada usa la resolución original.
        original.get_batch(np.linspace(0,n-1,16).astype(int).tolist()).asnumpy()
        if file_sha256(path)!=digest:raise ValueError('El archivo cambió durante la auditoría')
        return {'path':str(path),'sha256':digest,'n_frames':n,'fps':fps,'duration_sec':n/fps,
                'width':width,'height':height,'indices':indices,
                'hashes':[hashes[i] for i in indices],'decode_status':'ok','error':''}
    except Exception as exc:
        return {'path':str(path),'decode_status':'error','error':str(exc)}


def matching_frames(query,reference,threshold=10):
    """Requiere dos índices distintos de ambos videos y orden temporal creciente."""
    q=np.asarray(query,dtype=np.uint64);r=np.asarray(reference,dtype=np.uint64)
    xor=q[:,None]^r[None,:]
    distances=POPCOUNT[xor.view(np.uint8).reshape(len(q),len(r),8)].sum(axis=-1)
    locations=np.argwhere(distances<=threshold)
    for i,j in locations:
        later=locations[(locations[:,0]>i)&(locations[:,1]>j)]
        if len(later):
            i2,j2=later[0]
            return {'query_indices':[int(i),int(i2)],'reference_indices':[int(j),int(j2)],
                    'distances':[int(distances[i,j]),int(distances[i2,j2])]}
    return None


def candidate_matches(query,references,threshold):
    """Distancia vectorizada; nunca mezcla propietarios de frames de referencia."""
    result=[]
    for start in range(0,len(references),128):
        chunk=references[start:start+128]
        # Cada referencia puede tener menos de 16 índices únicos.
        hashes=np.concatenate([np.asarray(r['hashes'],dtype=np.uint64) for r in chunk])
        q=np.asarray(query['hashes'],dtype=np.uint64)
        xor=q[:,None]^hashes[None,:]
        d=POPCOUNT[xor.view(np.uint8).reshape(len(q),len(hashes),8)].sum(axis=-1)
        offset=0
        for ref in chunk:
            block=d[:,offset:offset+len(ref['hashes'])];offset+=len(ref['hashes'])
            if (block.min(axis=1)<=threshold).sum()<2:continue
            match=matching_frames(query['hashes'],ref['hashes'],threshold)
            if match:result.append((ref,match))
    return result


def csv_write(path,rows,fields):
    with Path(path).open('x',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('datasets/RLVS/Real Life Violence Dataset'))
    p.add_argument('--ref-manifest',type=Path,default=Path('dataset_manifest.csv'))
    p.add_argument('--output-dir',type=Path,default=Path('runs/rlvs_external_v3'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--threshold',type=int,default=10)
    p.add_argument('--historical-candidates',type=Path,default=Path('rlvs_duplicates.csv'))
    args=p.parse_args();out=args.output_dir
    if not 0<=args.threshold<=64 or args.workers<1:raise ValueError('Configuración inválida')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'audit_summary.json').exists():raise FileExistsError('Auditoría existente')
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'method':'Conservative exclusion of unresolved perceptual candidates, blind to model predictions',
          'amendment':'v1.1: sin adjudicación visual completa, se excluyen todos los candidatos no resueltos. No se los declara duplicados confirmados.',
          'decode':'Todos los frames decodificados a 64x64; 16 índices leídos además a resolución original.',
          'perceptual':'dHash64 sobre frames 64x64, 16 posiciones únicas; >=2 coincidencias ordenadas con el mismo propietario; Hamming <= threshold.',
          'threshold':args.threshold,'ref_manifest_sha256':file_sha256(args.ref_manifest),
          'ref_manifest_path':str(args.ref_manifest.resolve()),
          'historical_candidates_path':str(args.historical_candidates.resolve()),
          'historical_candidates_sha256':file_sha256(args.historical_candidates),
          'script_sha256':file_sha256(__file__),
          'limitations':['Detección perceptual incompleta, posibles falsos positivos y negativos.',
                        'Exclusión conservadora puede cambiar la distribución de evaluación.',
                        'No acredita independencia por fuente; RLVS tuvo exposición histórica.']}
    if (out/'audit_protocol.json').exists():
        saved=json.loads((out/'audit_protocol.json').read_text())
        for key in ['threshold','ref_manifest_sha256','script_sha256','historical_candidates_sha256']:
            if saved[key]!=plan[key]:raise ValueError('La auditoría cambió; usar una nueva carpeta.')
    else:write_json(out/'audit_protocol.json',plan)
    paths=sorted(str(p.resolve()) for p in args.root.rglob('*') if p.suffix.lower() in EXTENSIONS)
    reference_rows=list(csv.DictReader(args.ref_manifest.open()))
    refs=sorted(set(str(Path(r['path']).resolve()) for r in reference_rows))
    cache=out/'decode_inventory.jsonl'
    inspected={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            value=json.loads(line);inspected[value['path']]=value
    todo=[path for path in sorted(set(paths+refs)) if path not in inspected or
          inspected[path].get('sha256')!=file_sha256(path)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, cache.open('a') as stream:
        for i,value in enumerate(pool.map(inspect_video,todo,chunksize=1),1):
            inspected[value['path']]=value;stream.write(json.dumps(value)+'\n');stream.flush()
            if i%100==0:print(f'Decodificados {i}/{len(todo)} nuevos archivos',flush=True)
    invalid_refs=[path for path in refs if inspected[path]['decode_status']!='ok']
    if invalid_refs:raise RuntimeError(f'Referencias no auditadas: {invalid_refs}')
    references=[inspected[path] for path in refs]
    ref_digests={r['sha256']:r['path'] for r in references}
    candidates=[];decisions=[];kept=[];seen={}
    # Todos los pares internos se registran, incluso si un miembro ya se excluyó frente a RWF.
    valid=[inspected[path] for path in paths if inspected[path]['decode_status']=='ok']
    conflicts=conflicting_digests(valid)
    historical_paths={portable_video_id(r['path']) for r in csv.DictReader(args.historical_candidates.open())}
    internal_candidates=set()
    for i,video in enumerate(valid):
        for ref,match in candidate_matches(video,valid[:i],args.threshold):
            if ref['sha256']==video['sha256']:continue
            candidates.append({'path':video['path'],'reference':ref['path'],'kind':'rlvs_candidate',
                               'evidence':json.dumps(match)})
            # Sin adjudicación, excluir ambos para no escoger una etiqueta o escena favorable.
            internal_candidates.update([video['path'],ref['path']])
        if (i+1)%100==0:print(f'Pares internos revisados automáticamente {i+1}/{len(valid)}',flush=True)
    for i,path in enumerate(paths):
        value=inspected[path].copy();label=path_label(path)
        value.update(video_id=Path(path).relative_to(args.root.resolve()).as_posix(),label=label,
                     source_group='unknown:'+Path(path).relative_to(args.root.resolve()).as_posix(),
                     source_status='unknown',decision='include',reason='eligible_under_conservative_screen',
                     visual_review='not_adjudicated')
        if value['decode_status']!='ok':value.update(decision='exclude',reason='decode_error')
        elif label is None:value.update(decision='exclude',reason='unknown_label')
        elif value['sha256'] in conflicts:
            value.update(decision='exclude',reason='conflicting_labels_same_content')
        elif value['sha256'] in ref_digests:
            value.update(decision='exclude',reason='exact_rwf_duplicate')
            candidates.append({'path':path,'reference':ref_digests[value['sha256']], 'kind':'exact_rwf','evidence':value['sha256']})
        elif value['sha256'] in seen:
            value.update(decision='exclude',reason='exact_rlvs_duplicate')
        else:
            seen[value['sha256']]=path
            matches=candidate_matches(value,references,args.threshold)
            for ref,match in matches:
                candidates.append({'path':path,'reference':ref['path'],'kind':'rwf_candidate','evidence':json.dumps(match)})
            if matches:value.update(decision='exclude',reason='unresolved_perceptual_rwf_candidate')
            elif portable_video_id(path) in historical_paths:value.update(decision='exclude',reason='unresolved_historical_candidate')
            elif path in internal_candidates:value.update(decision='exclude',reason='unresolved_internal_candidate')
        decisions.append(value)
        if value['decision']=='include':
            kept.append({'path':path,'label':label,'split':'rlvs_test',
                         'duration_sec':round(value['duration_sec'],6),'fps':round(value['fps'],6)})
        if (i+1)%100==0:print(f'Cruce RWF revisado automáticamente {i+1}/{len(paths)}',flush=True)
    if {row['label'] for row in kept}!={'violence','non_violence'}:raise ValueError('Falta alguna clase')
    fields=['video_id','path','label','sha256','n_frames','duration_sec','fps','width','height','decode_status',
            'error','source_group','source_status','decision','reason','visual_review']
    csv_write(out/'auditoria_rlvs.csv',decisions,fields)
    csv_write(out/'inventario_rlvs.csv',decisions,fields[:11])
    csv_write(out/'candidatos_coincidencias.csv',candidates,['path','reference','kind','evidence'])
    csv_write(out/'rlvs_manifest_final.csv',kept,['path','label','split','duration_sec','fps'])
    csv_write(out/'grupos_fuente.csv',[r for r in decisions if r['decision']=='include'],
              ['video_id','path','source_group','source_status'])
    summary={'n_inventory':len(paths),'n_reference':len(refs),'n_eligible':len(kept),
             'classes':dict(Counter(r['label'] for r in kept)),
             'exclusions':dict(Counter(r['reason'] for r in decisions if r['decision']=='exclude')),
             'n_candidate_pairs':len(candidates),'source_groups_complete':False,'role':'external_exploratory',
             'conflicting_label_groups':len(conflicts),
             'manifest_sha256':file_sha256(out/'rlvs_manifest_final.csv'),
             'audit_protocol_sha256':file_sha256(out/'audit_protocol.json'),
             'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(out/'audit_summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
