"""Twenty new, individually isolated mutations, absent from tools/mutations.py."""
import os, shutil, subprocess, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BASE=Path('/tmp/nm-review2-ju9kw_xt'); SRC=BASE/'repo'; PY=SRC/'.venv/bin/python'
M=[
('H01','methods/reliability.py','W = np.repeat(weights, 2)','W = np.repeat(np.square(weights), 2)','Quadrato dei pesi nella covarianza Huber'),
('H02','methods/reliability.py','W = np.repeat(weights, 2)','W = np.ones(len(r))','Covarianza Huber ignora i pesi'),
('H03','methods/reliability.py','noise = 1.4826 * float(np.median(np.abs(r)))','noise = 1.2 * 1.4826 * float(np.median(np.abs(r)))','Solo scala della covarianza Huber aumentata del 20%'),
('H04','methods/reliability.py','cov = Linv.T @ Linv','cov = np.diag(np.diag(Linv.T @ Linv))','Eliminate correlazioni dalla covarianza'),
('E01','methods/reliability.py','return best, total, ok','return best, total, True','Convergenza spettrale sempre vera'),
('E02','methods/reliability.py','np.linalg.norm(Sx - lam * x) <= tol * lam','np.linalg.norm(Sx - lam * x) <= 100 * tol * lam','Residuo spettrale accettato cento volte oltre tolleranza'),
('X01','experiments/a7.py','[SEED, int(tune), yaw, trial]','[SEED, 0, yaw, trial]','Stessi dati per tuning e test'),
('X02','experiments/a7.py','np.asarray(score)[np.asarray(bad)]','np.asarray(score)[~np.asarray(bad)]','Soglia calcolata sulle pose buone'),
('X03','experiments/a7.py','rng.choice(ids, len(ids))','rng.choice(ids, len(ids), replace=False)','Bootstrap senza reinserimento'),
('X04','experiments/a7.py','vertices=MODEL.vertices * [1 + widen, 1, 1]','vertices=MODEL.vertices * [1 - widen, 1, 1]','Volto ristretto invece che allargato'),
('X05','experiments/a7.py','tune = c["tune"] == 1','tune = c["tune"] == 0','Soglia tarata sul test nel run'),
('X06','experiments/a7.py','30, 15, 5.0, 0.95','30, 15, 10.0, 0.95','Errore cattivo oltre dieci anziche cinque gradi'),
('X07','experiments/a7.py','rotation_error_deg(h.theta[:3], th[:3]), s["covariance"]','rotation_error_deg(r.theta[:3], th[:3]), s["covariance"]','Errore LS assegnato al fit Huber'),
('X08','experiments/a7.py','"20% clustered": test & exact & (o == 2)','"20% clustered": test & exact & (o == 1)','Gruppo scattered presentato come clustered'),
('T01','experiments/a6.py','prev = r.theta if r.status != "diverged" else None','prev = FIXED if r.status != "diverged" else None','Warm start usa sempre posa frontale'),
('T02','experiments/a6.py','1e3 * (c - a)','1e3 * (c - b)','Tempo totale tracking esclude inizializzazione'),
('C01','experiments/a4.py','OK_DEG = 1e-3','OK_DEG = 1.0','Successo bacino accetta un grado invece di 0.001'),
('C02','experiments/a4.py','np.abs(np.diff(F)) / F[:-1]','np.abs(np.diff(F)) / F[0]','Variazione relativa costo usa denominatore iniziale'),
('R01','methods/robust.py','d / (factor * TUKEY_C * s)','d / (TUKEY_C * s)','Tukey ignora fattore delle costanti variate'),
('D01','methods/dlt.py','P = np.linalg.solve(T, Vt[-1].reshape(3, 4) @ S)','P = T @ Vt[-1].reshape(3, 4) @ S','Denormalizzazione DLT applica T invece di inversa'),
]

def run(m):
    key,file,old,new,desc=m;dst=BASE/'mutants'/key
    if dst.exists():shutil.rmtree(dst)
    dst.mkdir(parents=True,exist_ok=True)
    for x in ['nmproj','app','tests','pytest.ini']:
        p=SRC/x
        if p.is_dir():shutil.copytree(p,dst/x,ignore=shutil.ignore_patterns('__pycache__'))
        else:shutil.copy2(p,dst/x)
    p=dst/'nmproj'/file;s=p.read_text();assert old in s,(key,old)
    p.write_text(s.replace(old,new))
    # Syntax errors are not credited as caught numerical errors.
    compile(p.read_text(),str(p),'exec')
    env=os.environ.copy();env['MPLCONFIGDIR']=str(BASE/'mpl');env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
    try:
        r=subprocess.run([str(PY),'-m','pytest','-q','-x','-p','no:cacheprovider'],cwd=dst,env=env,text=True,capture_output=True,timeout=240)
        out=r.stdout+r.stderr;(BASE/f'mutation-{key}.log').write_text(out)
        failed=next((s for s in out.splitlines() if s.startswith(('FAILED','ERROR'))),'')
        summary=next((s for s in reversed(out.splitlines()) if ' passed' in s or ' failed' in s),'')
        state='SURVIVED' if r.returncode==0 else 'CAUGHT' if 'FAILED' in failed else 'ERROR'
    except subprocess.TimeoutExpired:
        state='TIMEOUT';failed='';summary=''
    result=dict(id=key,description=desc,file=file,old=old,new=new,state=state,test=failed,summary=summary)
    print(json.dumps(result,ensure_ascii=False),flush=True);return result

if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:results=list(pool.map(run,M))
    (BASE/'mutations-new.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print('TOTAL', {s:sum(r['state']==s for r in results) for s in ['CAUGHT','SURVIVED','ERROR','TIMEOUT']},flush=True)
