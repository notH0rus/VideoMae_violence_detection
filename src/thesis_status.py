"""Estado verificable de evidencia para las hipótesis; nunca convierte trabajo pendiente en resultados."""
import argparse
import json
from pathlib import Path

from experiment_utils import file_sha256, write_json


def build_status(root,external,convergence):
    internal=root/'runs/rwf_final_20261106T034838970246Z'
    original=json.loads((internal/'analisis_complementario.json').read_text())
    ext_path=external/'analysis_external.json';conv_path=convergence/'analysis.json'
    ext=json.loads(ext_path.read_text()) if ext_path.exists() else None
    conv=json.loads(conv_path.read_text()) if conv_path.exists() else None
    stopped_path=convergence/'stopped_by_time_limit.json'
    stopped=json.loads(stopped_path.read_text()) if stopped_path.exists() else None
    planned=json.loads((convergence/'protocol.json').read_text()) if (convergence/'protocol.json').exists() else None
    completed_runs=[]
    if planned:
        for seed in planned['seeds']:
            for mode in planned['training_modes']:
                path=convergence/f'{mode}_seed_{seed}'/'completed.json'
                if path.exists():completed_runs.append(f'{mode}_seed_{seed}')
    evidence={
        'HE1':{'dimension':'Aprendizaje y convergencia operacional',
               'status':'comparación exploratoria terminada' if conv else ('comparación incompleta detenida por plazo del usuario' if stopped else 'experimentos pendientes de terminar'),
               'completed_runs':completed_runs,'required_runs':2*len(planned['seeds']) if planned else None,
               'result':conv['exact_sign_test'] if conv else None,
               'limit':'Criterio elegido con conocimiento del historial RWF; comparación bajo hiperparámetros y presupuesto fijos, sin demostración matemática de convergencia.'},
        'HE2':{'dimension':'Generalización',
               'status':'evidencia externa exploratoria disponible' if ext else 'evaluación externa pendiente',
               'result':{'n_samples':ext['n_samples'],'metrics':ext['metrics'],'differences':ext['differences']} if ext else None,
               'limit':'La exposición previa a RLVS y las fuentes incompletas mantienen pendiente una confirmación independiente.'},
        'HE3':{'dimension':'Rendimiento predictivo','status':'evidencia interna y externa exploratoria' if ext else 'evidencia interna exploratoria',
               'internal':{'n_samples':original['n_samples'],'roc_auc':original['roc_auc'],'mcnemar':original['mcnemar']},
               'external_mcnemar':ext['mcnemar'] if ext else None,
               'limit':'T0 incluye una cabeza aleatoria; McNemar solo contrasta aciertos. No prueba cambios de F1 ni toda la contribución del encoder.'},
        'HG':{'dimension':'Influencia general','status':'respaldo limitado al diseño y evidencia disponible',
              'limit':'Integrar HE1, HE2 y HE3; no afirmar confirmación general independiente.'}}
    return {'implementation_ready':True, 'external_evaluation_complete':bool(ext),
            'stopped_by_user_time_limit':stopped,
            'work_complete_for_current_exploratory_design':bool(ext and conv),
            'independent_confirmation_complete':False,'hypotheses':evidence,
            'sources_sha256':{str(path):file_sha256(path) for path in
                              [internal/'analisis_complementario.json',ext_path,conv_path] if path.exists()},
            'remaining_for_independent_confirmation':[
                'Conjunto verdaderamente no utilizado en decisiones previas y con auditoría de fuentes suficiente.',
                'Comparación confirmatoria fijada antes de observar ese conjunto; no sustituir por una partición retrospectiva de RLVS.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--external',type=Path,default=Path('runs/rlvs_external_v3'))
    p.add_argument('--convergence',type=Path,default=Path('runs/convergence_v1'))
    p.add_argument('--output',type=Path,default=Path('entregables/estado_hipotesis.json'))
    p.add_argument('--markdown',type=Path,default=Path('docs/ESTADO_HIPOTESIS.md'))
    args=p.parse_args();result=build_status(Path(__file__).resolve().parent.parent,args.external,args.convergence)
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
    lines=['# Estado de la evidencia por hipótesis','',
           'Este estado se genera desde los archivos de análisis; una ejecución pendiente no se cuenta como resultado.',
           '', '| Hipótesis | Estado | Límite |','|---|---|---|']
    for name,row in result['hypotheses'].items():
        lines.append(f"| {name} | {row['status']} | {row['limit']} |")
    lines.extend(['','## Evidencia publicada','',
                 '- [Validación interna RWF](../runs/rwf_final_20261106T034838970246Z/README.md).',
                 f'- [Evaluación externa exploratoria](../{args.external}/README.md).',
                 f'- [Protocolo de aprendizaje](../{args.convergence}/protocol.json).',
                 (f'- [Análisis de aprendizaje](../{args.convergence}/analysis.json).' if (args.convergence/'analysis.json').exists()
                  else f'- [Estado de la comparación de aprendizaje, interrumpida](../{args.convergence}/README.md).'),
                 '',f"Ejecuciones comparativas terminadas: {len(result['hypotheses']['HE1']['completed_runs'])} de {result['hypotheses']['HE1']['required_runs']}.",
                 '', 'La confirmación independiente permanece pendiente por acuerdo de alcance: se completa RWF y RLVS y se documenta la exposición previa de RLVS.'])
    args.markdown.parent.mkdir(parents=True,exist_ok=True)
    args.markdown.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
