from pathlib import Path
import csv,json,numpy as np
root=Path.cwd().parent
for tag in ('B2','B4a','B4b'):
 a=json.loads((root/'results'/tag/'report.json').read_text());b=json.loads((Path('results')/tag/'report.json').read_text())
 dif=[]
 for t1,t2 in zip(a['tables'],b['tables']):
  n=sum(r1!=r2 for r1,r2 in zip(t1['rows'],t2['rows']));dif.append([t1['title'],n])
 print('RERUN',tag,'valid',b['valid'],'table_rows_different',dif)
rows=list(csv.DictReader((root/'results/B3/gaps.csv').open()))
for dur in (.4,1,2):
 by={m:np.array([float(r['rmse_deg']) for r in rows if float(r['duration'])==dur and float(r['sigma'])==.4 and r['method']==m]) for m in ('linear','cubic','natural spline')}
 print('B3',dur,'linear_q50_q95_max',np.quantile(by['linear'],[.5,.95,1]).tolist(),'linear_beats_cubic_fraction',float(np.mean(by['linear']<=by['cubic'])))
# Sommario indipendente a confronto con tutte le mediane CSV originali.
d=json.loads(Path('audit_logs/independent.json').read_text());err=0
for key,sig in [('gaps_clean',0),('gaps_noisy',.4)]:
 for row in d[key]:
  for m,v in zip(d['gap_methods'],row[1:]):
   ref=np.median([float(r['rmse_deg']) for r in rows if float(r['duration'])==row[0] and float(r['sigma'])==sig and r['method']==m]);err=max(err,abs(v-ref))
print('B3 max_abs_independent_median_vs_CSV',err)
# Barycentric weights possono essere aggiornati con un nuovo nodo in O(n).
x=np.array([0.,.4,1.1,1.5]);y=np.array([1.,-2.,.5,3.]);z=.7;v=2.
w=np.array([1/np.prod(x[j]-np.delete(x,j)) for j in range(len(x))]);w2=np.r_[w/(x-z),1/np.prod(z-x)];xx=np.r_[x,z];yy=np.r_[y,v];q=np.linspace(.01,1.49,77);P=lambda t:np.sum(w2*yy/(t-xx))/np.sum(w2/(t-xx))
from scipy.interpolate import BarycentricInterpolator
print('barycentric_O_n_update_max_error',max(abs(np.array([P(t) for t in q])-BarycentricInterpolator(xx,yy,rng=0)(q))))
# Differenza semantica delle mutazioni sopravvissute.
from nmproj.methods import interp,ode,smooth
valid=np.ones(10,bool);valid[4:6]=False;t=np.arange(10.)
print('M14_hold_baseline',interp.fill(t,t,valid,'hold')[4:6].tolist(),'mutant_right',[6.,6.])
t=np.array([0.,.04,.2,.25]);x=np.array([0.,1.,-1.,2.]);original=ode.run('AB2',t,x,.2)
def mutated(ab_start=False,constant_ratio=False):
 yy=[x[0]];prev=None
 for k in range(1,len(t)):
  h=t[k]-t[k-1];fa=(x[k-1]-yy[-1])/.2
  if prev is None:y=yy[-1]+h*fa if ab_start else yy[-1]+h/2*(fa+(x[k]-(yy[-1]+h*fa))/.2)
  else:
   r=1 if constant_ratio else h/(t[k-1]-t[k-2]);y=yy[-1]+h*((1+r/2)*fa-r/2*prev)
  yy.append(y);prev=fa
 return yy
print('M17_AB2_original',original.tolist(),'mutant',mutated(constant_ratio=True))
print('M18_AB2_original',original.tolist(),'mutant',mutated(ab_start=True))
t=np.arange(0,20,.05);f=lambda s:np.sin(s)+.3*np.sin(2.3*s)
print('M23_delay_original',smooth.delay(t,f,f(t-.25)),'mutant',smooth.delay(t,f,f(t-.25),max_lag=.15))
# Durata misurata tra i campioni validi, usata come finestra interna.
h=.064;starts=np.linspace(0,h,10001,endpoint=False);meas=np.ceil((starts+.19)/h)*h-np.floor(starts/h)*h
print('fixed_gap_target',.19,'generated_valid_to_valid_median',float(np.median(meas)),'mean',float(np.mean(meas)))
