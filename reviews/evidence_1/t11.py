from ind import *
from nmproj.methods import linalg
# null vector accuracy under column scaling (exact known null vector)
rng=np.random.default_rng(0)
for sc in (0,3,6):
    e1=[];e2=[]
    for _ in range(50):
        B=rng.standard_normal((60,12)); v=rng.standard_normal(12); B-=np.outer(B@v,v)/(v@v)   # B v ~ 0
        d=10.**rng.uniform(-sc/2,sc/2,12); A=B*d; w=v/d; w/=np.linalg.norm(w)
        for f,e in((linalg.svd,e1),(lambda A:np.linalg.svd(A,full_matrices=False),e2)):
            x=f(A)[2][-1]; x=x*np.sign(x@w); e.append(np.linalg.norm((x-w)*d)/np.linalg.norm(w*d))
    print('scale range 1e',sc,'Jacobi',np.median(e1),'LAPACK',np.median(e2))
