from audit import *
from nmproj.methods import lsq

for m,f in lsq.METHODS.items():
    J,r=lsq.random_problem(np.random.default_rng(20261127),60,100,.1);ts=[]
    for i in range(300):
        st=time.perf_counter();f(J,r);ts.append((time.perf_counter()-st)*1e6)
    print('A3 our us',m,np.median(ts))
for m,fn in [('normal',lambda:np.linalg.solve(J.T@J,-J.T@r)),('qr',lambda:(lambda q:np.linalg.solve(q[1],-q[0].T@r))(np.linalg.qr(J))),('svd',lambda:(lambda q:q[2].T@(-(q[0].T@r)/q[1]))(np.linalg.svd(J,full_matrices=False)))]:
    ts=[]
    for i in range(300):
        st=time.perf_counter();fn();ts.append((time.perf_counter()-st)*1e6)
    print('A3 LAPACK us',m,np.median(ts))
T={s:[] for s in a6.STYLE};LT=[]
for trial in range(3):
    for r in a6.job(('medium',60,False,1000+trial)):T[r[4]].append(r[-1])
    rng=np.random.default_rng([a6.SEED,1000+trial])
    for th in a6.motion.trajectory(rng,60,a6.FRAMES)[1]:
        p=synthetic.generate(M,K,rng,th,'medium',sigma=1)
        st=time.perf_counter();t0=a6.dlt_lapack(p)
        solvers.solve('lm',p.X,p.u,K,t0);LT.append((time.perf_counter()-st)*1e3)
print('A6 serial ms',{k:float(np.median(v)) for k,v in T.items()},'DLT_LAPACK',np.median(LT))
