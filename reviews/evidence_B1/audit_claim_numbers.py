import json,csv
from pathlib import Path
import numpy as np
from scipy.interpolate import BarycentricInterpolator
from audit_independent import truth_record
root=Path.cwd().parent
b1=json.loads((root/'results/B1/report.json').read_text())
for t in b1['tables'][:3]:print('B1_SAVED',t['title'],t['rows'])
# Nuova verita' ottenuta senza importare nmproj.
_,tr,_,_=truth_record(20261202,0,duration=8,sigma=0)
for name,f,a,b in [('Runge',lambda s:1/(1+25*s*s),-1.,1.),('head',tr,2.,6.)]:
 q=np.linspace(a,b,2001)
 for n in (21,31):
  for kind,x in [('uniform',np.linspace(a,b,n)),('Chebyshev',(a+b)/2+(b-a)/2*np.cos((2*np.arange(n)+1)*np.pi/(2*n)))]:
   p=BarycentricInterpolator(x,f(x),rng=0)(q)
   print('RUNGE_INDEPENDENT',name,n,kind,float(max(abs(p-f(q)))))
ratios=[]
for dur in (.1,.2,.4):
 for trial in range(300):
  rng,f,t,x=truth_record(20261202,trial,sigma=0);s=rng.uniform(6,14-dur);valid=~((t>s)&(t<s+dur))
  if valid.all():valid[np.argmin(abs(t-s-dur/2))]=False
  k=np.flatnonzero(valid);miss=np.flatnonzero(~valid);j=np.searchsorted(k,miss[0])-1;ids=k[j-1:j+3];mid=t[miss][len(miss)//2]
  p3=float(BarycentricInterpolator(t[ids],x[ids],rng=0)(mid));ids5=np.r_[ids,k[j+3]];p4=float(BarycentricInterpolator(t[ids5],x[ids5],rng=0)(mid))
  ratios.append(abs(p4-p3)/max(abs(p3-f(mid)),1e-300))
print('ESTIMATE_INDEPENDENT','n',len(ratios),'median',float(np.median(ratios)),'fraction_factor10',float(np.mean((np.array(ratios)>.1)&(np.array(ratios)<10))))
# Verifica diretta dei rapporti salvati, separata dal riferimento indipendente.
rows=list(csv.DictReader((root/'results/B3/gaps.csv').open()));rr=np.array([float(r['rmse_deg']) for r in rows if r['method']=='estimate'])
print('ESTIMATE_SAVED','n',len(rr),'median',float(np.median(rr)),'fraction_factor10',float(np.mean((rr>.1)&(rr<10))))
