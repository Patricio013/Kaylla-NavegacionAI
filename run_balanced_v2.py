import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parent
ROOT=BASE/'datasets/navigation_balanced_v2'
NAME='balanced_v2_full_v1'
REPORT=BASE/'reports/balanced_v2_full_v1'


def main():
    REPORT.mkdir(parents=True,exist_ok=False)
    status={'phase':'preflight','pid':os.getpid(),'app_model_changed':False,'reserved_test_used':False}
    def save(phase,**extra):
        status.update(phase=phase,updated_at_utc=datetime.now(timezone.utc).isoformat(),**extra)
        (REPORT/'pipeline_status.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
    def run(phase,script,*args):
        save(phase)
        with (REPORT/f'{phase}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(BASE/script),*map(str,args)],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        verification=json.loads((ROOT/'verification.json').read_text())
        if not verification['complete'] or verification['common_val']!=600:
            raise ValueError('Dataset verification incomplete.')
        comparison_check=json.loads((ROOT/'comparison_verification.json').read_text())
        if not (comparison_check['image_bytes_identical'] and comparison_check['original_class_labels_identical']):
            raise ValueError('Common comparison is not equivalent to the baseline.')
        pilot=json.loads((BASE/'datasets/partial_experiments/balanced_v2_pilot_640_v1/job_status.json').read_text())
        if pilot['phase']!='complete':
            raise ValueError('Pilot must finish successfully before full training.')
        run('training','train_partial.py','--root',ROOT,'--name',NAME,'--train','--epochs',50,'--imgsz',640,'--batch',2,'--threads',4)
        weights=BASE/f'runs/partial/{NAME}/weights/best.pt'
        run('common_validation','analyze_partial_model.py','--weights',weights,'--data',ROOT/'common.yaml',
            '--output',REPORT/'common_analysis','--common-classes')
        run('extended_validation','analyze_partial_model.py','--weights',weights,'--data',ROOT/'data.yaml',
            '--output',REPORT/'extended_analysis')
        for confidence in ['0.45','0.25']:
            run('own_scenes_'+confidence.replace('.',''),'probe_detector.py','--weights',weights,
                BASE.parent/'visiondataset/cositas','--output',REPORT/('own_conf'+confidence.replace('.','')),
                '--confidence',confidence,'--frames-per-video',40,'--interval-seconds',2)
        baseline=json.loads((BASE/'reports/partial_model_analysis_v3/analysis.json').read_text(encoding='utf-8'))
        current=json.loads((REPORT/'common_analysis/analysis.json').read_text(encoding='utf-8'))
        comparison={'baseline':baseline['aggregate'],'v2_common_11_classes':current['aggregate'],
                    'deltas':{key:current['aggregate'][key]-value for key,value in baseline['aggregate'].items()
                              if key in current['aggregate'] and isinstance(value,(int,float))},
                    'common_validation_images':current['validation_images'],
                    'new_13_class_metrics_are_not_comparable_to_old_11_class_macro':True,
                    'own_scenes_are_qualitative_development_examples_not_an_unseen_test':True,
                    'app_model_changed':False,'reserved_test_used':False}
        (REPORT/'comparison.json').write_text(json.dumps(comparison,indent=2,ensure_ascii=False),encoding='utf-8')
        lines=['# Comparación del detector v2','',
               'Evaluación común sobre 600 imágenes y las 11 clases anteriores. El conjunto extendido añade perros y plantas en maceta.',
               '', '| Métrica | Anterior | V2 | Diferencia |','|---|---:|---:|---:|']
        for key,delta in comparison['deltas'].items():
            lines.append(f'| {key} | {baseline["aggregate"][key]:.5f} | {current["aggregate"][key]:.5f} | {delta:+.5f} |')
        lines+=['','Las métricas por clase y por tamaño están en common_analysis y extended_analysis.',
                'Las escenas propias son ejemplos de desarrollo sin anotación exhaustiva: no permiten calcular precisión ni distancia real.',
                'El modelo de la aplicación permanece sin cambios. La selección del modelo requiere revisar regresiones por clase y ejemplos propios.']
        (REPORT/'RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        save('complete',weights=str(weights),results=str(REPORT/'RESULTADOS.md'))
    except BaseException as error:
        save('failed',error=repr(error))
        raise


if __name__=='__main__': main()
