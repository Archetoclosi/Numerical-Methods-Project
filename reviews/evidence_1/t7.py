from ind import *
import inspect,re
from multiprocessing import Pool
src=inspect.getsource(solvers._wolfe)
def patch(c2,lazy):
    s=src.replace('c2=0.1',f'c2={c2}')
    if lazy:
        s=s.replace('Fa, ga = s.fg(phi + a * p)','rr=s.obj.r((phi+a*p)/s.D); Fa=np.inf if rr is None else 0.5*float(rr@rr)')
        s=s.replace('            da = float(ga @ p)','            ga=(s.obj.jac((phi+a*p)/s.D).T@rr)/s.D\n            da = float(ga @ p)')
    ns={'np':np}; exec(s,ns); solvers._wolfe=ns['_wolfe']
def job(a):
    t,c2,lazy=a; patch(c2,lazy); rng=np.random.default_rng([20261128,t]); p=synthetic.generate(M,K,rng,sigma=1.); t0=solvers.perturb(p.theta,rng,15)
    ref=solvers.solve('lm',p.X,p.u,K,p.theta,tol=1e-9).theta
    return [(lambda r:(red(r.theta[:3],ref[:3])<1e-3,r.iterations,r.n_f,r.n_j))(solvers.solve(n,p.X,p.u,K,t0)) for n in('gd','fr','pr')]
if __name__=='__main__':
    for c2,lazy in ((.1,False),(.1,True),(.4,True),(.9,True),(.01,True)):
        with Pool() as P: R=P.map(job,[(t,c2,lazy) for t in range(100)],chunksize=5)
        for i,n in enumerate(('gd','fr','pr')):
            x=np.array([r[i] for r in R],float); o=x[x[:,0]==1]; print('c2',c2,'lazy',lazy,n,'succ',x[:,0].mean(),'it,nf,nj',np.median(o[:,1:],axis=0),'tot',np.median(o[:,2]+o[:,3]))
    # LM failures from far
    for t in range(100):
        rng=np.random.default_rng([20261128,t]); p=synthetic.generate(M,K,rng,sigma=1.); t0=solvers.perturb(p.theta,rng,150,translation=.5)
        r=solvers.solve('lm',p.X,p.u,K,t0)
        if r.status!='converged': print('LM fail',t,r.status,'z',r.theta[5],'true z',p.theta[5],'F',r.history['F'][-1],'grad',r.history['grad'][-1])
