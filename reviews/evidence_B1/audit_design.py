import json,numpy as np
from pathlib import Path
from nmproj.problems import signal
from nmproj.methods import smooth
rng=np.random.default_rng(20261204)
# Riproduci soltanto il consumo del generatore nella parte condizionamento.
for start in (0.,10.,60.,600.,3600.):
 for _ in range(50):t=start+np.sort(rng.uniform(0,.5,9));x=np.cos(5*t)+.1*rng.standard_normal(9)
specs=[('EMA',None),('exact92',.064/np.log(2))]+[(f'{"causal" if c else "centered"}_p{p}_w{w}',(w,p,c)) for c in (False,True) for p in (2,3) for w in (.2,.4,.6,1.)]
rows={k:[] for k,_ in specs}
for trial in range(40):
 truth=signal.make_truth(rng,30);r=signal.record(rng,truth,30,.4,0);t,x=r.t,r.x;n=len(t)
 for name,spec in specs:
  W=np.zeros((n,n));finite=np.ones(n,bool)
  if spec is None:
   W[0,0]=1
   for k in range(1,n):W[k]=.5*W[k-1];W[k,k]+=.5
  elif isinstance(spec,float):
   W[0,0]=1
   for k in range(1,n):
    z=(t[k]-t[k-1])/spec;q=np.exp(-z);A=-np.expm1(-z)/z-q;B=1+np.expm1(-z)/z
    W[k]=q*W[k-1];W[k,k-1]+=A;W[k,k]+=B
  else:
   width,p,causal=spec
   for k in range(n):
    lo,hi=(t[k]-width,t[k]) if causal else (t[k]-width/2,t[k]+width/2);idx=np.flatnonzero((t>=lo)&(t<=hi))
    if len(idx)<=p+1:finite[k]=False;continue
    u=(t[idx]-t[k])/max(abs(t[idx]-t[k]));V=np.vander(u,p+1,increasing=True)
    W[k,idx]=np.linalg.pinv(V)[0]
  m=(t>2)&(t<28)&finite;noise=np.random.default_rng(1).standard_normal(n);WM=W[m];y=WM@x
  if m.sum()<10:rows[name].append([float('nan')]*5);continue
  expected=np.sqrt(np.mean(np.sum(WM**2,axis=1))-np.sum(np.mean(WM,axis=0)**2))
  rows[name].append([float(m.sum()/np.sum((t>2)&(t<28))),float(np.std(WM@noise)),float(expected),float(np.sqrt(np.mean((y-truth(t[m]))**2))),float(m.sum())])
out={k:{'median_coverage_seed1noise_expectednoise_rmse_n':np.nanmedian(v,axis=0).tolist(),'minimum_coverage':float(np.nanmin(np.array(v)[:,0]))} for k,v in rows.items()}
# Ritardo stimato ripetuto su griglie e segnali diversi: no assertion di ritardo universale.
# Gap contro la distribuzione misurata (gli intervalli validi comprendono entrambi i bordi).
from nmproj.problems import sigillum
measured=json.loads(Path('results/B1/distributions.json').read_text());gaps=[]
rr=np.random.default_rng(33)
for _ in range(500):
 r=signal.record(rr,signal.make_truth(rr,60),60,0,.1)
 seg=sigillum.Segment(r.t,r.x,r.x,r.x,r.valid,np.full(len(r.t),'safe'))
 gaps.extend(sigillum.gaps(seg)[:,1])
out['gaps_generated_quantiles']=np.quantile(gaps,[.05,.5,.75,.95,.99]).tolist()
out['gaps_measured_quantiles']=[measured['gap'][i] for i in (2,4,5,6,7)]
Path('audit_logs/design.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
