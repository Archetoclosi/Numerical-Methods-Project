import os,shutil,subprocess,json,sys
from pathlib import Path
base=Path.cwd();target=base/'mutant';target.mkdir(exist_ok=True)
for name in ('nmproj','app','tests'):
 shutil.copytree(base/name,target/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(base/'results/B1',target/'results/B1',dirs_exist_ok=True)
shutil.copy2(base/'pytest.ini',target/'pytest.ini')
mutations=[
 ('M01','nmproj/problems/sigillum.py','MAX_STEP = 1.0','MAX_STEP = 0.2','segmentazione prematura'),
 ('M02','nmproj/problems/sigillum.py','ALPHA = 0.5','ALPHA = 0.25','inversione EMA errata'),
 ('M03','nmproj/problems/sigillum.py','/ np.sqrt(6)','/ np.sqrt(4)','normalizzazione rumore errata'),
 ('M04','nmproj/problems/signal.py','correlation * z[k - 1]','0.0 * z[k - 1]','jitter senza memoria'),
 ('M05','nmproj/methods/tridiag.py','d = 6 * np.diff(s)','d = 3 * np.diff(s)','RHS spline dimezzato'),
 ('M06','nmproj/methods/tridiag.py','b[0] += h[0]','b[0] -= h[0]','condizione not-a-knot errata'),
 ('M07','nmproj/methods/tridiag.py','b[i] - a[i] * cp[i - 1]','b[i] + a[i] * cp[i - 1]','eliminazione Thomas segno errato'),
 ('M08','nmproj/methods/tridiag.py','s[1:] -= a[1:] * x[:-1]','s[1:] += a[1:] * x[:-1]','Jacobi segno errato'),
 ('M09','nmproj/methods/tridiag.py','x[i] += omega *','x[i] += 1.0 *','SOR ignora omega'),
 ('M10','nmproj/methods/tridiag.py','res[-1] <= tol','res[-1] <= np.sqrt(tol)','arresto prematuro'),
 ('M11','nmproj/methods/tridiag.py','return float((be / (1 - al)).max())','return float((be / (1 - al)).min())','limite GS usa minimo'),
 ('M12','nmproj/methods/interp.py','xn[k:] - xn[:-k]','xn[k:] + xn[:-k]','differenze divise denominatore errato'),
 ('M13','nmproj/methods/interp.py','w = np.prod(x_new - np.asarray(xn, float))','w = np.sum(x_new - np.asarray(xn, float))','nuovo nodo denominatore errato'),
 ('M14','nmproj/methods/interp.py','out[lo + 1:hi] = x[lo]\n','out[lo + 1:hi] = x[hi]\n','hold prende il futuro'),
 ('M15','nmproj/methods/interp.py','(tq - t[lo]) / (t[hi] - t[lo])','(t[hi] - tq) / (t[hi] - t[lo])','lineare inverte il tempo'),
 ('M16','nmproj/methods/interp.py','np.abs(c2[-1] * np.prod','np.abs(2 * c2[-1] * np.prod','stima errore raddoppiata'),
 ('M17','nmproj/methods/ode.py','r = h / (a - prev[0])','r = 1.0','AB2 assume passo costante'),
 ('M18','nmproj/methods/ode.py','y_new = y + h / 2 * (fa + f(p, xb))','y_new = y + h * fa','AB2 avvio Euler anziche Heun'),
 ('M19','nmproj/methods/ode.py','y = xb + (y - xb) * np.exp(-h / tau)','y = xa + (y - xa) * np.exp(-h / tau)','held usa estremo opposto'),
 ('M20','nmproj/methods/ode.py','s = (xb - xa) / h','s = (xa - xb) / h','ingresso lineare pendenza errata'),
 ('M21','nmproj/methods/smooth.py','(t[k] - width, t[k]) if causal','(t[k] - width / 2, t[k] + width / 2) if causal','finestra causale vede futuro'),
 ('M22','nmproj/methods/smooth.py','truth(t[ok] - d)','truth(t[ok] + d)','ritardo segno errato'),
 ('M23','nmproj/methods/smooth.py','max_lag=0.4','max_lag=0.15','ricerca ritardi troncata'),
 ('M24','nmproj/methods/tridiag.py','return 2 / (1 + np.sqrt(1 - rho_jacobi**2))','return 1.0','Young ignorato'),
]
results=[];tests=sorted(str(p.relative_to(target)) for p in (target/'tests').glob('test_b*.py'))
env=os.environ.copy();env.update(SIGILLUM_RESULTS=str(target/'absent'),TMPDIR=str(base/'tmp'),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(target))
for id,path,old,new,desc in mutations:
 p=target/path;original=p.read_text();assert original.count(old)==1,(id,original.count(old));p.write_text(original.replace(old,new))
 for folder in (target/'nmproj').rglob('__pycache__'):shutil.rmtree(folder)
 try:
  cmd=[sys.executable,'-m','pytest','-q',*tests];r=subprocess.run(cmd,cwd=target,env=env,capture_output=True,text=True,timeout=60)
  log=r.stdout+r.stderr;(base/'audit_logs'/f'{id}.txt').write_text(log)
  result={'id':id,'file':path,'description':desc,'before':old,'after':new,'exit':r.returncode,'summary':next((l for l in reversed(log.splitlines()) if 'passed' in l or 'failed' in l),'')}
 except subprocess.TimeoutExpired:result={'id':id,'timeout':True}
 finally:p.write_text(original)
 results.append(result);print(json.dumps(result),flush=True)
 (base/'audit_logs/mutations.json').write_text(json.dumps(results,indent=2))
print('CAUGHT',sum(r.get('exit')==1 for r in results),'SURVIVED',sum(r.get('exit')==0 for r in results),'TOTAL',len(results),flush=True)
