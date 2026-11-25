from ind import *
# 1 jacobian mpmath-free complex? use scipy approx 3-point over own residual
from scipy.optimize._numdiff import approx_derivative
rng=np.random.default_rng(1); e=[]
for _ in range(200):
    p=synthetic.generate(M,K,rng); D=approx_derivative(lambda t:res(t,p.X,p.u),p.theta,method='3-point')
    e.append(np.linalg.norm(D-camera.jacobian(p.theta,p.X,K))/np.linalg.norm(D))
print('jac max rel',max(e))
# 2 LM / GN vs scipy
d={'lm':[],'gn':[]};F=[]
for i in range(200):
    rng=np.random.default_rng([77,i]); p=synthetic.generate(M,K,rng,sigma=2.0); t0=solvers.perturb(p.theta,rng,20)
    s=least_squares(res,t0,args=(p.X,p.u),method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,x_scale='jac',max_nfev=20000)
    for m in d:
        r=solvers.solve(m,p.X,p.u,K,t0); d[m].append(ang(r.theta[:3],s.x[:3]))
        if m=='lm': F.append(r.history['F'][-1]/s.cost-1)
for m in d: print(m,'max/median ang diff vs scipy',max(d[m]),np.median(d[m]), 'n>1e-4',sum(np.array(d[m])>1e-4))
print('F rel diff range',min(F),max(F))
# 3 IRLS vs direct minimisation of per-landmark Huber/Tukey with the same s
for loss in ('huber','tukey'):
  for frac in (0.,.1,.2,.3):
    D=[];st=[];c=[]
    for i in range(40):
        rng=np.random.default_rng([5,i]); p=synthetic.generate(M,K,rng,synthetic.sample_pose(rng,yaw=60),sigma=1.,outlier_fraction=frac)
        r=robust.solve(loss,p.X,p.u,K,solvers.perturb(p.theta,rng,5)); c.append(r.converged)
        s=r.scale
        def obj(z):
            th=z/sc; dd=np.linalg.norm(res(th,p.X,p.u).reshape(-1,2),axis=1)
            if loss=='huber':
                k=1.345*s; return np.where(dd<=k,dd**2/2,k*dd-k*k/2).sum()
            k=4.685*s; return (k*k/6*(1-np.maximum(0,1-(dd/k)**2)**3)).sum()
        sc=np.linalg.norm(camera.jacobian(r.theta,p.X,K),axis=0)
        z=minimize(obj,r.theta*sc,method='BFGS',options=dict(gtol=1e-9)).x
        z=minimize(obj,z,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-13,maxiter=20000,initial_simplex=None)).x if False else z
        # independent start: truth
        z2=minimize(obj,p.theta*sc,method='BFGS',options=dict(gtol=1e-9)).x
        D.append(ang(z2[:3]/sc[:3],r.theta[:3]))
        S_again=robust.mad_scale(res(r.theta,p.X,p.u)); st.append(abs(S_again/s-1))
    print(loss,frac,'median/95% ang diff to scipy (deg)',np.median(D),np.percentile(D,95),'conv',np.mean(c),'scale fixed pt',max(st))
# 4 AUC
from sklearn.metrics import roc_auc_score
import csv
rows=list(csv.DictReader(open('../copy/results/A7/trials.csv')))
bad=np.array([float(r['rot_deg'])>5 for r in rows])
for n in('covariance','noise','kappa_scaled','kappa_raw','eye','sigma_min'):
    s=np.array([float(r[n]) for r in rows])*(-1 if n in('eye','sigma_min') else 1)
    print('auc',n,roc_auc_score(bad,s),rel.auc(s,bad))
