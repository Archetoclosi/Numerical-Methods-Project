import sys, json, csv, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize, line_search
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import mannwhitneyu

ROOT = Path('/tmp/nm-audit.F1TuSs/repo')
sys.path.insert(0, str(ROOT))
from nmproj.methods import solvers, robust, reliability as rel, lsq, dlt
from nmproj.problems import camera, face_model, synthetic

# Input model shared; projection, residuals, numerical Jacobians, objective and
# reference optimization below are independent of nmproj.
M, K = face_model.load(), camera.default_intrinsics()
def proj(t, X, K):
    P = Rot.from_rotvec(t[:3]).apply(X) + t[3:]
    q = P @ K.T
    return q[:, :2] / q[:, 2, None]
def fun(t, X, u, K): return (u-proj(t, X, K)).ravel()
def jac(t, X, u, K): return approx_derivative(lambda z: fun(z,X,u,K), t, method='3-point')
def angle(t, v): return np.degrees((Rot.from_rotvec(t[:3])*Rot.from_rotvec(v[:3]).inv()).magnitude())
def ref_fit(t0, X, u, K):
    return least_squares(fun, t0, args=(X,u,K), jac='3-point', method='lm',
                         ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=3000)

def a4():
    dif, status = [], {}
    for seed in range(20):
        rng = np.random.default_rng([20261128,seed])
        p = synthetic.generate(M,K,rng,sigma=1)
        t0 = solvers.perturb(p.theta,rng,15)
        ref = ref_fit(t0,p.X,p.u,K)
        r = solvers.solve('lm',p.X,p.u,K,t0)
        dif.append([angle(r.theta,ref.x), abs(fun(r.theta,p.X,p.u,K)@fun(r.theta,p.X,p.u,K)/2-ref.cost)])
        status[r.status] = status.get(r.status,0)+1
    print('A4 LM vs independent SciPy 20 cases max angle/cost difference',np.max(dif,axis=0),status)
    class Quadratic:
        def fg(self,x): return float(0.5*x@x),x.copy()
    z = np.array([1.])
    q = solvers._wolfe(Quadratic(),z,.5,z,-z,1e-8,max_eval=1)
    print('WOLFE quadratic max_eval=1 result',q,'curvature ratio',abs(q[2]@(-z))/abs(z@(-z)))
    q = solvers._wolfe(Quadratic(),z,.5,z,-z,1e-20)
    print('WOLFE quadratic default max_eval=25 result',q,'curvature ratio',abs(q[2]@(-z))/abs(z@(-z)))
    orig = solvers._wolfe
    counts = dict(calls=0, curvature=0, armijo=0, max_ratio=0., significant=0)
    def wrapped(s,phi,F,g,p,a0,**kw):
        res = orig(s,phi,F,g,p,a0,**kw)
        if res:
            a,Fa,ga=res; d=float(g@p); ratio=abs(float(ga@p))/abs(d)
            counts['calls']+=1
            if ratio > .1*(1+1e-10):
                counts['curvature']+=1
                counts['significant']+=int(np.linalg.norm(g)>1e-5)
                counts['max_ratio']=max(counts['max_ratio'],ratio)
            counts['armijo']+=int(Fa>F+1e-4*a*d+1000*np.finfo(float).eps*abs(F))
        return res
    solvers._wolfe=wrapped
    try:
        for seed in range(20):
            rng=np.random.default_rng([20261128,seed]); p=synthetic.generate(M,K,rng,sigma=1)
            for deg in (15,150):
                t0=solvers.perturb(p.theta,np.random.default_rng(seed),deg)
                for name in ('gd','fr','pr'): solvers.solve(name,p.X,p.u,K,t0)
    finally: solvers._wolfe=orig
    print('WOLFE actual 120 fits',counts)
    # Same shared scale and independent residual with SciPy CG; equal max iterations.
    rows=[]
    for seed in range(10):
        rng=np.random.default_rng([20261128,seed]); p=synthetic.generate(M,K,rng,sigma=1)
        t0=solvers.perturb(p.theta,rng,15); D=np.linalg.norm(jac(t0,p.X,p.u,K),axis=0)
        def fg(v):
            t=v/D; r=fun(t,p.X,p.u,K)
            return .5*r@r,(jac(t,p.X,p.u,K).T@r)/D
        rr=minimize(fg,t0*D,jac=True,method='CG',options={'gtol':1e-8,'norm':2,'maxiter':1000,'c2':.1})
        ours=solvers.solve('pr',p.X,p.u,K,t0)
        rows.append([ours.iterations,rr.nit,angle(ours.theta,rr.x/D),np.linalg.norm(rr.jac)])
    print('A4 PR+ vs SciPy CG medians ours it/scipy it/angle/gradient',np.median(rows,axis=0),'maxangle',np.max(rows,axis=0)[2])

def covariance():
    rng=np.random.default_rng(54321); X=M.points('medium'); sigma=.2
    for yaw in (0,90,170):
        t=np.r_[Rot.from_euler('xyz',[5,-yaw,0],degrees=True).as_rotvec(),0,0,60]
        clean=proj(t,X,K); J=jac(t,X,clean,K); C=sigma**2*np.linalg.inv(J.T@J)
        w=t[:3]; a=np.linalg.norm(w); W=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])
        Jr=np.eye(3) if a<1e-10 else np.eye(3)-(1-np.cos(a))/a**2*W+(a-np.sin(a))/a**3*W@W
        rawpred=np.degrees(np.sqrt(np.trace(C[:3,:3])))
        tangentpred=np.degrees(np.sqrt(np.trace(Jr@C[:3,:3]@Jr.T)))
        errs=[]; pred=[]; delta=[]
        for _ in range(600):
            u=clean+sigma*rng.normal(size=clean.shape); fit=ref_fit(t,X,u,K)
            errs.append(angle(fit.x,t)); delta.append(fit.x-t)
            Jfit=jac(fit.x,X,u,K); s2=2*fit.cost/(u.size-6)
            pred.append(np.degrees(np.sqrt(s2*np.trace(np.linalg.inv(Jfit.T@Jfit)[:3,:3]))))
        empirical=np.cov(np.array(delta),rowvar=False)
        print('COV yaw',yaw,'N=600 rms/raw-known/tangent-known/median-estimated',
              np.sqrt(np.mean(np.square(errs))),rawpred,tangentpred,np.median(pred),
              'trace raw empirical/pred',np.trace(empirical[:3,:3])/np.trace(C[:3,:3]))
    # Model error that the ideal data sweeps omit: modest anisotropic face shape.
    t=np.r_[Rot.from_euler('xyz',[10,-55,0],degrees=True).as_rotvec(),0,0,60]
    for stretch in (1.,1.03,1.1):
        clean=proj(t,X*np.array([stretch,1.,1.]),K); E=[]; P=[]
        for _ in range(100):
            u=clean+.5*rng.normal(size=clean.shape); rr=ref_fit(t,X,u,K)
            J=jac(rr.x,X,u,K); C=(2*rr.cost/(u.size-6))*np.linalg.inv(J.T@J)
            E.append(angle(rr.x,t)); P.append(np.degrees(np.sqrt(np.trace(C[:3,:3]))))
        print('MODEL x stretch',stretch,'median actual/pred',np.median(E),np.median(P),'bad>5%',np.mean(np.array(E)>5),'flag>2.5%',np.mean(np.array(P)>2.5))

def auc():
    R=np.genfromtxt(ROOT/'results/A7/trials.csv',delimiter=',',names=True)
    for threshold in (2,5,10):
        bad=R['rot_deg']>threshold
        print('AUC threshold',threshold,'bad',sum(bad),end=' ')
        for n in ('covariance','noise','kappa_scaled','kappa_raw','eye','sigma_min'):
            s=R[n]*(-1 if n in ('eye','sigma_min') else 1)
            # Independent SciPy Mann-Whitney U equals pairwise ROC area incl ties.
            au=mannwhitneyu(s[bad],s[~bad],method='asymptotic').statistic/(sum(bad)*sum(~bad))
            print(n,round(au,6),end='; ')
            if threshold==5: assert abs(au-rel.auc(s,bad))<1e-12
        print()
    for frac in (0,.2):
        for noise in (.5,1,2,4):
            m=(R['outliers']==frac)&(R['sigma']==noise); b=R['rot_deg'][m]>5
            print('AUC subgroup frac/noise',frac,noise,'bad',sum(b), 'of',sum(m),
                  {n:rel.auc(R[n][m],b) for n in ('covariance','noise','kappa_raw','kappa_scaled')})
    e=abs(R['inverse_power']/R['svd_squared']-1)
    print('IP actual rel error median/p95/max',np.quantile(e,[.5,.95,1]),'above 1e-8',sum(e>1e-8))

def robust_check():
    rows=[]
    for seed in range(12):
        rng=np.random.default_rng([20261129,seed]); theta=synthetic.sample_pose(rng,yaw=60)
        p=synthetic.generate(M,K,rng,theta,sigma=1,outlier_fraction=.2)
        t0=solvers.perturb(theta,rng,10); fit=robust.solve('huber',p.X,p.u,K,t0)
        # Freeze final scale: minimize exactly the same radial Huber objective,
        # using one norm per landmark, not SciPy's default component-wise Huber.
        res=fun(fit.theta,p.X,p.u,K); scale=max(1.4826*np.median(abs(res)),.05); c=1.345*scale
        def radial(t): return np.linalg.norm(fun(t,p.X,p.u,K).reshape(-1,2),axis=1)
        rr=least_squares(radial,fit.theta,loss='huber',f_scale=c,jac='3-point',
                         ftol=1e-13,xtol=1e-13,gtol=1e-13,max_nfev=3000,x_scale='jac')
        d=radial(fit.theta); cost=lambda d: np.where(d<=c,.5*d*d,c*d-.5*c*c).sum()
        rows.append([angle(fit.theta,rr.x), cost(d)-rr.cost,fit.passes,fit.converged])
    print('ROBUST 12 fits radial Huber fixed final scale max angle/cost, median passes',
          np.max(rows,axis=0)[:2],np.median(rows,axis=0)[2], 'converged',sum(np.array(rows)[:,3]))

def linear():
    rng=np.random.default_rng(888); errors=[]
    for cond in (1,1e4,1e7):
        U=np.linalg.qr(rng.normal(size=(60,6)))[0]; V=np.linalg.qr(rng.normal(size=(6,6)))[0]
        A=(U*np.geomspace(1,1/cond,6))@V.T; b=rng.normal(size=60)
        ref=np.linalg.lstsq(A,-b,rcond=None)[0]
        print('LSQ cond',cond, {k:np.linalg.norm(f(A,b)-ref)/np.linalg.norm(ref) for k,f in lsq.METHODS.items()})

if __name__=='__main__':
    for name in sys.argv[1:] or ['a4','covariance','auc','robust_check','linear']:
        print('\n###',name,flush=True); globals()[name](); sys.stdout.flush()
