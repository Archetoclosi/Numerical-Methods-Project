import json,os,traceback,contextlib,io
from pathlib import Path
from fastapi.testclient import TestClient
from app.server import app
from nmproj.problems import sigillum
root=Path.cwd()/'privacy_fixture';subject=root/'PERSONA_FITTIZIA_ALFA';subject.mkdir(parents=True,exist_ok=True)
p=subject/'SESS_PROVA.jsonl';records=[{'timestamp':1700000000000+k*60,'scenario_label':'safe','feature':{'head_present':True,'yaw':float(k),'pitch':0.,'gaze_score':.1},'name':'NOME_FITTIZIO_BETA'} for k in range(100)]
p.write_text('\n'.join(json.dumps(r) for r in records));os.environ['SIGILLUM_RESULTS']=str(root)
client=TestClient(app);text=client.get('/api/b1?source=sigillum').text
print('standard_fixture HTTP',client.get('/api/b1?source=sigillum').status_code,'path_name_leaks',any(s in text for s in ('PERSONA_FITTIZIA_ALFA','SESS_PROVA','NOME_FITTIZIO_BETA')),'absolute_timestamp_leaks','1700000000000' in text)
records[0]['scenario_label']='NOME_FITTIZIO_GAMMA';p.write_text('\n'.join(json.dumps(r) for r in records));text=client.get('/api/b1?source=sigillum').text
print('free_label_name_leaks','NOME_FITTIZIO_GAMMA' in text)
p.unlink();p.mkdir()
try:client.get('/api/b1?source=sigillum')
except Exception as e:
 buf=''.join(traceback.format_exception(e));print('invalid_session_exception',type(e).__name__,'private_path_in_exception',str(p) in buf)
 print('exception_tail',buf.splitlines()[-1])
# Bug visuale API B3: conteggio valori nel solo buco osservato.
for dur in (.4,2.):
 d=client.get(f'/api/b3?duration={dur}&seed=0').json();missing=[x is None for x in d['x']];print('B3',dur,'missing',sum(missing),'linear_values',sum(x is not None for x in d['methods']['linear']['values']),'values_outside_gap',sum(y is not None and not m for y,m in zip(d['methods']['linear']['values'],missing)))
