"""Riferimenti indipendenti: non importa nmproj."""
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.interpolate import CubicSpline, BarycentricInterpolator
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
Q=np.array([0,.01,.05,.25,.5,.75,.95,.99,1.])
DT=np.array([.030,.045,.048,.057,.064,.070,.079,.097,.267])
def draw(rng,n):
 z=rng.standard_normal(n)
 for k in range(1,n):z[k]=.45*z[k-1]+np.sqrt(1-.45**2)*z[k]
 return np.exp(np.interp(ndtr(z),Q,np.log(DT)))
def truth_record(seed,trial,duration=20,sigma=.4,width=(.08,.25),hold=(.8,3),sway=1,jitter=True,noise_rho=0,dt_scale=1):
 rng=np.random.default_rng([seed,trial]); centers=[];t=rng.uniform(*hold)
 while t<duration:centers.append(t);t+=rng.uniform(*hold)
 levels=np.r_[0.,rng.uniform(-25,25,len(centers))];levels[2::2]*=.15
 widths=rng.uniform(*width,len(centers));freq=rng.uniform(.2,.5);phase=rng.uniform(0,2*np.pi)
 def f(s):
  s=np.asarray(s);return levels[0]+sum(d*.5*(1+np.tanh((s-c)/w)) for c,w,d in zip(centers,widths,np.diff(levels)))+sway*np.sin(2*np.pi*freq*s+phase)
 dt=draw(rng,int(duration/.03)+2) if jitter else np.full(int(duration/.03)+2,.064)
 t=np.r_[0.,np.cumsum(dt*dt_scale)];t=t[t<=duration]
 noise=rng.standard_normal(len(t))
 for k in range(1,len(t)):noise[k]=noise_rho*noise[k-1]+np.sqrt(1-noise_rho**2)*noise[k]
 x=f(t)+sigma*noise;rng.poisson(0)
 return rng,f,t,x

def gaps(trials=300,sigma=.4,durations=(.1,.2,.4,.7,1,2,4),**kw):
 rows=[]
 for dur in durations:
  vals=[]
  for trial in range(trials):
   rng,f,t,x=truth_record(20261202,trial,sigma=sigma,**kw);s=rng.uniform(6,14-dur)
   valid=~((t>s)&(t<s+dur))
   if valid.all():valid[np.argmin(abs(t-s-dur/2))]=False
   ids=np.flatnonzero(valid);miss=np.flatnonzero(~valid);j=np.searchsorted(ids,miss[0])-1;lo,hi=ids[j:j+2];v=[]
   queries=t[miss]
   preds=[np.full(len(miss),x[lo]),np.interp(queries,t[ids],x[ids])]
   for count in (2,3,4):
    idx=np.r_[ids[max(0,j-count+1):j+1],ids[j+1:j+count+1]]
    preds.append(BarycentricInterpolator(t[idx],x[idx],rng=0)(queries))
   idx=ids[(t[ids]>=t[lo]-2)&(t[ids]<=t[hi]+2)]
   for ends in ('natural','not-a-knot'):preds.append(CubicSpline(t[idx],x[idx],bc_type=ends)(queries))
   vals.append([np.sqrt(np.mean((p-f(queries))**2)) for p in preds])
  rows.append([dur,*np.median(vals,axis=0).tolist()])
 return rows
if __name__=='__main__':
 out={'gap_methods':['hold','linear','cubic','quintic','septic','natural spline','not-a-knot spline']}
 out['gaps_clean']=gaps(sigma=0);out['gaps_noisy']=gaps()
 for key,kw in [('slow',{'width':(.3,.6),'hold':(2.,4.)}),('fast',{'width':(.02,.05),'hold':(.3,1.)}),('uniform',{'jitter':False}),('low_noise',{})]:
  out[key]=gaps(trials=150,sigma=.05 if key=='low_noise' else .4,durations=(.2,.4,1,2),**kw)
 # Estimatore B1: var(delta^2 raw)=6 sigma^2; var(delta^2 EMA)=5 sigma^2/6.
 out['ideal_noise_ratio']=6/np.sqrt(5)
 d=draw(np.random.default_rng(17),500000)
 out['jitter_pearson']=float(np.corrcoef(d[:-1],d[1:])[0,1]);out['jitter_quantiles']=np.quantile(d,Q).tolist()
 # Guadagno in rumore EMA; il seme 1 originale e molti semi indipendenti.
 def ema(x):
  y=x.copy()
  for k in range(1,len(x)):y[k]=.5*(x[k]+y[k-1])
  return y
 t=np.arange(0,30,.064);mask=(t>2)&(t<28)
 out['ema_noise_seed1']=float(np.std(ema(np.random.default_rng(1).standard_normal(len(t)))[mask]))
 out['ema_noise_1000seeds']=np.quantile([np.std(ema(np.random.default_rng(k).standard_normal(len(t)))[mask]) for k in range(1000)],[.05,.5,.95]).tolist()
 out['ema_noise_theory']=1/np.sqrt(3)
 Path('audit_logs/independent.json').write_text(json.dumps(out,indent=2))
 for k,v in out.items():print(k,v)
