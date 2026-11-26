import json, warnings
import numpy as np
from scipy.interpolate import CubicSpline,BarycentricInterpolator
from scipy.linalg import solve_banded
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from nmproj.methods import tridiag as tri,interp,ode,smooth
from nmproj.problems import signal,sigillum
from pathlib import Path
out={}
# Ampia gamma di griglie, inclusi estremi con rapporti grandi.
errs=[]
for seed in range(30):
 rng=np.random.default_rng(seed);t=np.r_[0.,np.cumsum(np.exp(rng.uniform(-3,1,29)))];x=np.sin(t)+rng.normal(0,.1,len(t));xx=np.linspace(t[0],t[-1],1001)
 for bc in ('natural','not-a-knot'):
  a,b,c,d=tri.spline_system(t,x,bc);m=tri.moments(t,tri.thomas(a,b,c,d),bc)
  ref=CubicSpline(t,x,bc_type=bc)
  errs.append([np.max(abs(tri.evaluate(t,x,m,xx)-ref(xx))),np.max(abs(m-ref(t,2)))])
out['spline_max_abs']=np.max(errs,axis=0).tolist()
# Zero rhs.
a,b,c,d=tri.spline_system(np.arange(6.),np.ones(6))
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 out['zero_rhs']={name:dict(zip(['converged','iterations','residual'],[r.converged,r.iterations,r.residuals[-1]])) for name in ('jacobi','gauss_seidel','sor') for r in [getattr(tri,name)(a,b,c,d,max_iter=10)]}
# Il limite 1/3 riguarda l'errore infinito, non impone una traiettoria al residuo.
n=60;A=4*np.eye(n)+np.eye(n,k=1)+np.eye(n,k=-1);G=np.linalg.solve(np.tril(A),-np.triu(A,1));H=A@G@np.linalg.inv(A)
v=np.ones(n)
out['gs']={'rho_theory':float((.5*np.cos(np.pi/(n+1)))**2),'norm_G_inf':float(np.linalg.norm(G,np.inf)),'norm_H_2':float(np.linalg.norm(H,2))}
for key,v in [('constant',v),('alternating',(-1.)**np.arange(n)),('eigenvector',np.real(np.linalg.eig(G)[1][:,np.argmax(abs(np.linalg.eigvals(G)))]))]:
 r=v.copy();rates=[]
 for k in range(10):nr=G@r;rates.append(float(np.linalg.norm(nr)/np.linalg.norm(r)));r=nr
 out['gs'][key]=rates
# Young su griglia fortemente irregolare not-a-knot.
t=np.r_[0.,np.cumsum([100.,1.,.01,.01,1.])];x=np.sin(t)
a,b,c,d=tri.spline_system(t,x,'not-a-knot');A=tri.dense(a,b,c);D=np.diag(b);L=np.tril(A,-1);U=np.triu(A,1);j=np.linalg.solve(D,-L-U);rho=max(abs(np.linalg.eigvals(j)));w=tri.optimal_omega(rho)
rad=lambda om:float(max(abs(np.linalg.eigvals(np.linalg.solve(D+om*L,(1-om)*D-om*U)))))
out['young_irregular']={'h':np.diff(t).tolist(),'eig_J':[[v.real,v.imag] for v in np.linalg.eigvals(j)],'rho_J':float(rho),'omega_young':float(w),'rho_SOR_young':rad(w),'rho_SOR_1':rad(1),'best_scan':min([(rad(o),float(o)) for o in np.arange(.5,1.2,.001)])}
# ODE: solve_ivp indipendente sul vero ingresso, ordini su passi non uniformi.
orders={}
for method in ode.METHODS[:-1]:
 es=[]
 for n in (100,200,400):
  u=np.arange(n+1)/n;t=u+.08*np.sin(2*np.pi*u)/(2*np.pi);f=lambda s:np.sin(2*np.pi*s)
  fn=None if method.startswith('exact') else f
  ref=solve_ivp(lambda s,y:(f(s)-y)/.1,(0,1),[0.],t_eval=t,rtol=1e-12,atol=1e-14).y[0]
  es.append(float(max(abs(ode.run(method,t,f(t),.1,true_x=fn)-ref))))
 orders[method]={'errors':es,'order':float(np.log2(es[-2]/es[-1]))}
out['irregular_orders']=orders
rng=np.random.default_rng(8);t=np.r_[0.,np.cumsum(rng.uniform(.01,.1,100))];x=rng.normal(size=len(t));ref=[x[0]]
for k in range(1,len(t)):
 a,b=t[k-1:k+1];xa,xb=x[k-1:k+1]
 ref.append(solve_ivp(lambda s,y:((xa+(xb-xa)*(s-a)/(b-a))-y)/.2,(a,b),[ref[-1]],rtol=1e-12,atol=1e-14).y[0,-1])
out['exact_linear_ivp_max']=float(max(abs(ode.run('exact, linear input',t,x,.2)-ref)))
# Cancellazione della formula esatta per h/tau molto piccolo.
t=np.array([0.,1e-10]);x=np.array([0.,1.]);out['tiny_step']={'computed':float(ode.run('exact, linear input',t,x,1.)[-1]),'stable_expected':float(1e-10/2-1e-20/6)}
# Fits rispetto a polyfit e Savitzky-Golay uniforme (interior, finestra 7).
t=np.arange(101)*.1;x=np.random.default_rng(1).normal(size=101);y=smooth.smooth(t,x,.65,2);ref=savgol_filter(x,7,2)
out['savgol_max_interior']=float(np.nanmax(abs(y[4:-4]-ref[4:-4])))
es=[]
for seed in range(50):
 rng=np.random.default_rng(seed);t=3600+np.sort(rng.uniform(0,.5,12));x=rng.normal(size=12);t0=t[6]
 ref=np.polyval(np.polyfit(t-t0,x,3),0)
 es.extend([abs(smooth.local_fit(t,x,t0,3,s)-ref) for s in ('qr','normal')])
out['localfit_polyfit_max']=float(max(es))
t=np.arange(0,20,.051);f=lambda s:np.sin(2*s)+.2*np.sin(5*s)
out['delay_known']=smooth.delay(t,f,f(t-.123))
# Dimostra che residui piccoli con guadagno non unitario possono alterare il ritardo migliore.
out['delay_gain_sensitivity']={str(g):smooth.delay(t,lambda s:10+s,g*(10+t-.1)) for g in (1,.99,.9)}
Path('audit_logs/compare.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
