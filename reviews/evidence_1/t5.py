from ind import *
from multiprocessing import Pool
# variants of line-search methods: lazy gradient count, FR with periodic restart
def make_first(direction, restart=None):
    # copy of logic via monkeypatch: wrap direction with counter
    st={'k':0}
    def d(g,go):
        st['k']+=1
        if restart and st['k']%restart==0: return 0.0
        return direction(g,go)
    run=solvers._first_order(d)
    def f(obj,t0,**kw):
        st['k']=0; return run(obj,t0,**kw)
    return f
fr=lambda g,go: float(g@g)/float(go@go)
V={'fr':solvers.cg_fr,'fr_restart6':make_first(fr,6),'fr_restart12':make_first(fr,12),'pr':solvers.cg_pr,'gd':solvers.gradient_descent,'lm':solvers.levenberg_marquardt,'gn':solvers.gauss_newton}
def job(a):
    ang_,t,tr=a; rng=np.random.default_rng([20261128,t]); p=synthetic.generate(M,K,rng,sigma=1.)
    t0=solvers.perturb(p.theta,rng,ang_,translation=tr)
    ref=solvers.solve('lm',p.X,p.u,K,p.theta,tol=1e-9).theta; out=[]
    for n,f in V.items():
        o=solvers.Objective(p.X,p.u,K)
        mi=1000
        r=f(o,t0,max_iter=mi) if n not in() else None
        out.append((red(r.theta[:3],ref[:3])<1e-3,r.iterations,r.n_f,r.n_j,r.status))
    return out
if __name__=='__main__':
    for an,tr in ((15,.1),(150,.1),(150,0.),(150,.5),(90,.5)):
        with Pool() as P: R=P.map(job,[(an,t,tr) for t in range(100)],chunksize=5)
        print('angle',an,'transl',tr)
        for i,n in enumerate(V):
            x=[r[i] for r in R]; ok=[y for y in x if y[0]]
            from collections import Counter
            print('  %-12s success %.2f it %.0f nf %.0f nj %.0f'%(n,np.mean([y[0] for y in x]),*(np.median([y[k] for y in ok]) if ok else np.nan for k in(1,2,3))),dict(Counter(y[4] for y in x if not y[0])))
