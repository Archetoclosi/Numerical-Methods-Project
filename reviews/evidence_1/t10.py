from ind import *
import cv2, time
# GN asymptotic ratio: spectral radius of I - (JTJ)^-1 H at minimizer, H by numerical gradient jacobian
kinds={"zero":{}, "noise 1 px":dict(sigma=1.),"noise 4 px":dict(sigma=4.),"20% outliers":dict(sigma=1.,outlier_fraction=.2)}
for n,kw in kinds.items():
    R=[];W=[]
    for t in range(100):
        rng=np.random.default_rng([20261129,t]); p=synthetic.generate(M,K,rng,**kw)
        th=solvers.solve('lm',p.X,p.u,K,p.theta,tol=1e-11).theta
        f=lambda x:camera.jacobian(x,p.X,K).T@camera.residuals(x,p.X,p.u,K)
        J=camera.jacobian(th,p.X,K); D=np.linalg.norm(J,axis=0)
        H=np.column_stack([(f(th+e/d*1e-4*np.linalg.norm(D*0+1))-f(th-e/d*1e-4*np.linalg.norm(D*0+1)))/(2e-4*np.sqrt(6)/d) for e,d in zip(np.eye(6),D)])
        R.append(max(abs(np.linalg.eigvals(np.eye(6)-np.linalg.solve(J.T@J,H)))))
    print(n,'theoretical GN ratio median',np.median(R),'max',max(R))
# jacobi vs lapack column scaling
from nmproj.methods import linalg
rng=np.random.default_rng(0)
