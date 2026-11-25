from ind import *
from multiprocessing import Pool
# A5: sensitivity
CFG={'base':{},'sigma 0.25':dict(sigma=.25),'sigma 3':dict(sigma=3.),'100 pts':dict(subset='large')}
def job(a):
    cfg,mode,f,t,k,tk=a; kw=dict(sigma=1.,subset='medium'); kw.update(CFG[cfg])
    rng=np.random.default_rng([20261129,t]); th=synthetic.sample_pose(rng,yaw=60)
    p=synthetic.generate(M,K,rng,th,outlier_fraction=f,outlier_mode=mode,**kw); t0=solvers.perturb(th,rng,10)
    w0=robust.weights
    def w(l,d,s):
        if l=='huber': return np.minimum(1,k*s/np.maximum(d,1e-300))
        return np.maximum(0,1-(d/(tk*s))**2)**2
    robust.weights=w
    try:
        h=robust.solve('huber',p.X,p.u,K,t0); tu=robust.solve('tukey',p.X,p.u,K,t0); ht=robust.solve('tukey',p.X,p.u,K,h.theta); l=robust.solve('ls',p.X,p.u,K,t0)
        t_true=robust.solve('tukey',p.X,p.u,K,th)
    finally: robust.weights=w0
    import cv2; cv2.setRNGSeed(t+1); ok,wv,_,_=cv2.solvePnPRansac(p.X,p.u,K,None,reprojectionError=4.,iterationsCount=300)
    e=lambda x:red(x.theta[:3],th[:3])
    # oracle: LS on inliers
    g=~p.is_outlier; o=solvers.solve('lm',p.X[g],p.u[g],K,th)
    return e(l),e(h),e(tu),e(ht),red(wv[:,0],th[:3]),e(o),e(t_true),h.converged,tu.converged
if __name__=='__main__':
    print('cols: LS Huber Tukey Tukey<-Huber RANSAC oracleLS Tukey<-truth | over5: Huber Tukey T<-H | conv H T')
    for cfg,mode,k,tk in [('base','scattered',1.345,4.685),('base','clustered',1.345,4.685),('base','scattered',2.0,6.),('base','clustered',2.0,6.),('base','clustered',1.0,3.5),('sigma 0.25','clustered',1.345,4.685),('sigma 3','clustered',1.345,4.685),('100 pts','clustered',1.345,4.685)]:
      for f in (0.,.2,.3,.4):
        with Pool() as P: R=np.array(P.map(job,[(cfg,mode,f,t,k,tk) for t in range(150)],chunksize=10),float)
        print(cfg,mode,k,tk,f,np.round(np.median(R[:,:7],axis=0),2),'| >5:',np.round((R[:,1:4]>5).mean(0),2),'| conv',R[:,7:].mean(0).round(2))
