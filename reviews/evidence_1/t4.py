from ind import *
from multiprocessing import Pool
Y=(0,30,60,90)
def job(a):
    y,v,s,f,t=a; rng=np.random.default_rng([9,y,t])
    th=np.r_[synthetic.euler_to_rotvec(y*rng.choice([-1,1]),rng.uniform(-30,30),rng.uniform(-20,20)),0,0,rng.uniform(40,100)]
    p=synthetic.generate(M,K,rng,th,'medium',v,s,f); t0=solvers.perturb(th,rng,10)
    r=robust.solve('huber',p.X,p.u,K,t0); rs=robust.solve('ls',p.X,p.u,K,t0)
    J=camera.jacobian(r.theta,p.X,K);q=camera.residuals(r.theta,p.X,p.u,K)
    sw=np.sqrt(np.repeat(r.weights,2)); Cw=np.linalg.inv((sw[:,None]*J).T@(sw[:,None]*J))
    rob=np.degrees(r.scale*np.sqrt(np.trace(Cw[:3,:3])))
    Jl=camera.jacobian(rs.theta,p.X,K);ql=camera.residuals(rs.theta,p.X,p.u,K)
    ls=rel.scores(Jl,ql)['covariance']
    ci=np.linalg.inv(Jl.T@Jl);robls=np.degrees(robust.mad_scale(ql)*np.sqrt(np.trace(ci[:3,:3])))
    return f,s,red(r.theta[:3],th[:3]),rob,red(rs.theta[:3],th[:3]),ls,robls
if __name__=='__main__':
    with Pool() as P: R=np.array(P.map(job,[(y,v,s,f,t) for y in Y for v in(False,True) for s in(.5,1,2,4) for f in(0.,.2) for t in range(40)],chunksize=20))
    f,s,eh,ch,el,cl,cr=R.T
    for n,m in (('all',f>=0),('no out',f==0),('20% out',f>0)):
        print(n,'LS: bad',(el[m]>5).mean(),'AUC',rel.auc(cl[m],el[m]>5),'| Huber: bad',(eh[m]>5).mean(),'AUC(weighted cov)',rel.auc(ch[m],eh[m]>5), 'good rejected@2.5: LS',np.mean(cl[m&(el<=5)]>2.5),'Huber',np.mean(ch[m&(eh<=5)]>2.5),'caught Huber',np.mean(ch[m&(eh>5)]>2.5))
        print('   of poses good under Huber, rejected by LS criterion',np.mean(cl[m&(eh<=5)]>2.5))
