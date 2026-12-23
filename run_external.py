"""Cierra controles y evalúa T0/T1 en RLVS sin modificar los modelos."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

from experiment_utils import file_sha256, write_json, environment_info
from external_validation import verify_freeze

RWF_RUN='runs/rwf_final_20261106T034838970246Z'
EXPECTED={'T0':'7affe12ba37767eb99f12a29db68602772aff74c04088796eb49170294b87057',
          'T1':'75fc57a477a179791861529a3d8fd04bb565f515f42870fc23606a26263e8b35'}


def prepare(root):
    project=Path(__file__).resolve().parent
    summary=json.loads((root/'audit_summary.json').read_text())
    audit_plan=json.loads((root/'audit_protocol.json').read_text())
    if audit_plan['script_sha256']!=file_sha256(project/'audit_rlvs.py'):
        raise ValueError('El código de auditoría cambió; repetir la auditoría en una nueva versión.')
    if summary['audit_protocol_sha256']!=file_sha256(root/'audit_protocol.json'):
        raise ValueError('Protocolo de auditoría modificado.')
    manifest=root/'rlvs_manifest_final.csv'
    if summary['manifest_sha256']!=file_sha256(manifest):raise ValueError('Manifiesto modificado después de auditoría')
    rows=list(csv.DictReader(manifest.open()))
    reference_manifest=Path(audit_plan['ref_manifest_path'])
    if file_sha256(reference_manifest)!=audit_plan['ref_manifest_sha256']:
        raise ValueError('Las referencias de auditoría cambiaron.')
    cache={}
    with (root/'decode_inventory.jsonl').open() as stream:
        for line in stream:
            value=json.loads(line);cache[value['path']]=value
    references=list(csv.DictReader(reference_manifest.open()))
    for row in references:
        path=str(Path(row['path']).resolve())
        if path not in cache or cache[path]['decode_status']!='ok' or file_sha256(path)!=cache[path]['sha256']:
            raise ValueError(f'Referencia no verificada o modificada: {path}')
    audits=list(csv.DictReader((root/'auditoria_rlvs.csv').open()))
    if len(audits)!=summary['n_inventory'] or len(rows)!=summary['n_eligible']:
        raise ValueError('Inventario incoherente.')
    selected={r['path']:r for r in audits if r['decision']=='include'}
    if set(selected)!={r['path'] for r in rows}:raise ValueError('Elegibilidad incoherente.')
    digests=[r['sha256'] for r in selected.values()]
    if len(set(digests))!=len(digests):raise ValueError('Copias exactas internas retenidas.')
    models={name:str((project/RWF_RUN/'checkpoints'/filename).resolve()) for name,filename in
             [('T0','initial_model.pt'),('T1','best_model.pt')]}
    for name,path in models.items():
        if file_sha256(path)!=EXPECTED[name]:raise ValueError('El modelo actual no coincide con el de RWF publicado.')
    processor=(project/RWF_RUN/'checkpoints/best_model_hf').resolve()
    # Verificación real de todos los tensores de entrada, sin producir predicciones.
    from video_dataset import ViolenceVideoDataset
    from transformers import VideoMAEImageProcessor
    import torch
    processor_instance=VideoMAEImageProcessor.from_pretrained(processor,local_files_only=True)
    ds=ViolenceVideoDataset(manifest,'rlvs_test',augment=False,processor=processor_instance,
                            error_log_path=root/'preflight_errors.log')
    for i,(pixels,label) in enumerate(ds):
        if tuple(pixels.shape)!=(16,3,224,224) or not torch.isfinite(pixels).all():
            raise ValueError('Entrada inválida.')
        if (i+1)%100==0:print(f'Preprocesamiento verificado {i+1}/{len(ds)}',flush=True)
    code=['evaluate.py','video_dataset.py','experiment_utils.py','external_validation.py',
          'run_external.py','analyze_external.py','analyze_rwf.py','comparar_T0_T1.py','audit_rlvs.py']
    artifacts=[project/name for name in code]+[Path(p) for p in models.values()]+[
        manifest,root/'audit_protocol.json',root/'audit_summary.json',root/'auditoria_rlvs.csv',
        root/'grupos_fuente.csv',processor/'preprocessor_config.json',processor/'config.json',reference_manifest,
        Path(audit_plan['historical_candidates_path']),project/'docs/PROTOCOLOS_TESIS.md']
    if file_sha256(audit_plan['historical_candidates_path'])!=audit_plan['historical_candidates_sha256']:
        raise ValueError('Los candidatos históricos cambiaron después de auditoría.')
    protocol_doc=project/'entregables/Protocolo de evaluacion externa con RLVS.docx'
    if protocol_doc.exists():artifacts.append(protocol_doc)
    freeze={'created_utc':datetime.now(timezone.utc).isoformat(),'evaluation_role':'external_exploratory',
            'manifest_path':str(manifest.resolve()),'n_samples':len(rows),'models':models,
            'processor_path':str(processor),'base_model_revision':'488eb9a0565f257b32866000305c8178965eb9f64b',
            'artifacts_sha256':{str(p.resolve()):file_sha256(p) for p in artifacts},
            'video_sha256':{path:r['sha256'] for path,r in selected.items()},
            'preflight':{'n_processed':len(ds),'shape':[16,3,224,224],'all_finite':True},
            'audit_amendment':'Conservative exclusion of all unresolved candidates; no confirmed visual adjudication.',
            'source_groups_complete':False}
    write_json(root/'freeze.json',freeze);write_json(root/'entorno_preflight.json',environment_info())
    verify_freeze(root/'freeze.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=Path('runs/rlvs_external_v3'))
    p.add_argument('--execute',action='store_true');args=p.parse_args();root=args.run_dir.resolve()
    if not (root/'freeze.json').exists():prepare(root)
    freeze=verify_freeze(root/'freeze.json')
    if not args.execute:
        print('Datos y modelos cerrados. Usa --execute para inferencia.');return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Se requiere CUDA para la ejecución fijada.')
    project=Path(__file__).resolve().parent
    for name,path in freeze['models'].items():
        results=root/f'resultados_{name}_rlvs.json'
        if results.exists():
            result=json.loads(results.read_text())
            if result.get('freeze_sha256')!=file_sha256(root/'freeze.json'):raise ValueError('Resultado ajeno al cierre.')
            continue
        subprocess.run([sys.executable,'-u',str(project/'evaluate.py'),'--model_path',path,
              '--manifest_path',freeze['manifest_path'],'--split','rlvs_test','--seed','42','--batch_size','4',
              '--processor_path',freeze['processor_path'],'--base_model_revision',freeze['base_model_revision'],
              '--freeze_path',str(root/'freeze.json'),'--output_prefix',f'{name}_rlvs','--output_dir',str(root),
              '--error_log_path',str(root/f'errores_carga_{name}.log')],check=True)
    if not (root/'analysis_external.json').exists():
        subprocess.run([sys.executable,str(project/'analyze_external.py'),'--run-dir',str(root)],check=True)
    subprocess.run([sys.executable,str(project/'comparar_T0_T1.py'),'--t0',str(root/'resultados_T0_rlvs.json'),
                    '--t1',str(root/'resultados_T1_rlvs.json'),'--output_csv',str(root/'tabla_comparativa.csv'),
                    '--output_png',str(root/'grafico_comparativo.png')],check=True)
    print(f'Evaluación externa exploratoria completada: {root}',flush=True)


if __name__=='__main__':main()
