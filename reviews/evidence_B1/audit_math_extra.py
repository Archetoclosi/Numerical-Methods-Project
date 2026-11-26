import numpy as np
from nmproj.methods import interp,ode
from pathlib import Path
# Un estimatore con un nodo extra non e' un limite superiore.
x=np.array([0.,1.,2.,3.]);extra=4.;f=lambda t:np.prod(np.asarray(t)[...,None]-np.arange(5.),axis=-1);c=interp.divided_differences(x,f(x))
print('error_estimate_counterexample','estimated',float(interp.error_estimate(x,c,extra,f(extra),1.5)),'actual',float(abs(f(1.5)-interp.newton(x,c,1.5))))
# La deviazione standard, riferita allo stesso filtro continuo, non e' zero dopo un restart.
t=np.arange(0,12.01,.05);x=t.copy();x[(t>9)&(t<10)]=np.nan;y=ode.run('exact, linear input',t,x,.1,restart_after=.5);k=np.flatnonzero(t>=10)[0];ref=t-.1+.1*np.exp(-t/.1)
print('restart_ramp','error_against_signal',float(abs(y[k]-t[k])),'error_against_continuous_filter',float(abs(y[k]-ref[k])))
# I predicati della claim B2 sul transitorio non esaminano alcun transitorio.
from nmproj.experiments.b2 import claims
keys={'jacobi_it':39.,'gauss_seidel_it':25.,'sor_it':21.,'best_it':22.,'gersh':.5,'rho_j':.5,'rho_gs':.25,'rho_gs_numpy':.309,'gs_bound':1/3}
def agg(kind,ends,n,key,fn=np.median):
 v=keys[key]
 if kind=='gap at the end' and ends=='not-a-knot':v={'gersh':.91,'jacobi_it':39.,'sor_it':27.}.get(key,v)
 return v
T={1000:{'thomas':419.,'jacobi':229.,'gauss_seidel':9000.,'sor':8000.,'lapack':23.}}
rows=[{'jacobi_err':1e-12,'gauss_seidel_err':1e-12,'sor_err':1e-12,'thomas_vs_lapack':2e-16}]
c=claims(dict(agg=agg,T=T,rows=rows))[2]
print('B2_claim3_guard_without_trajectory',c[2])
