from ind import *
from nmproj.experiments import a6
from nmproj.problems import motion
from time import perf_counter
# A6 fixed start: z of truth 55..65 vs other distances; yaw amp
def run(zc,subset,lat,starts,speed=60,tr=6,amp=40.,sigma=1.):
    out={s:[[],[],0] for s in starts}
    for t in range(tr):
        rng=np.random.default_rng([1,t]); _,poses,_=motion.trajectory(rng,speed,100,yaw_amplitude=amp)
        poses=poses.copy(); poses[:,5]+=zc-60; poses[:,3]+=lat
        for k,th in enumerate(poses):
            p=synthetic.generate(M,K,rng,th,subset,sigma=sigma); ref=solvers.solve('lm',p.X,p.u,K,th).theta
            for s,f in starts.items():
                r=solvers.solve('lm',p.X,p.u,K,f(p)); out[s][0].append(r.iterations); out[s][1].append(red(r.theta[:3],ref[:3])>.1)
    return {s:('%.2f'%np.mean(v[0]),'%.2f%%'%(100*np.mean(v[1]))) for s,v in out.items()}
fx=lambda p:np.r_[np.zeros(5),60.]
def weak(p):  # cheap fixed using image centroid and size
    return np.r_[np.zeros(3),0,0,60.]
for zc,lat in ((60,0),(40,0),(100,0),(100,15),(40,-8),(200,0)):
    for amp in (40.,85.):
        print('z',zc,'lat',lat,'amp',amp,run(zc,'medium',lat,{'fixed':fx},amp=amp), 'small',run(zc,'small',lat,{'fixed':fx},amp=amp))
# warm vs speed with iteration diffs: sign test on 4.46 vs 4.85
import csv
R=list(csv.DictReader(open('../copy/results/A6/frames.csv')))
for sp in ('20','60','200'):
    a={}
    for r in R:
        if r['subset']=='medium' and r['speed']==sp and r['gaps']=='0' and r['start'] in('warm','dlt'): a.setdefault((r['start'],r['trial']),[]).append(int(r['iterations']))
    d=[np.mean(a['warm',str(t)])-np.mean(a['dlt',str(t)]) for t in range(20)]
    print('speed',sp,'warm-dlt per motion mean %.3f sd of mean %.3f'%(np.mean(d),np.std(d)/20**.5),'neg',sum(np.array(d)<0))
# time of DLT with LAPACK
def lap(A): return np.linalg.svd(A,full_matrices=False)
p=synthetic.generate(M,K,np.random.default_rng(0),sigma=1.)
def tm(f): 
    T=[]
    for _ in range(300):
        a=perf_counter();f();T.append(perf_counter()-a)
    return 1e3*np.median(T)
for s in('medium','large'):
    p=synthetic.generate(M,K,np.random.default_rng(0),np.r_[.1,.2,0,0,0,60],s,sigma=1.)
    print(s,'DLT ours ms',tm(lambda:dlt.solve(p.X,p.u,K,'calibrated_hartley')),'pixel (no Hartley)',tm(lambda:dlt.solve(p.X,p.u,K,'pixel')),end=' ')
    o=dlt.linalg.svd; dlt.linalg.svd=lap
    print('DLT LAPACK svd ms',tm(lambda:dlt.solve(p.X,p.u,K,'calibrated_hartley')),end=' '); dlt.linalg.svd=o
    print('LM from truth+5deg',tm(lambda:solvers.solve('lm',p.X,p.u,K,solvers.perturb(p.theta,np.random.default_rng(1),5))))
# A3: timing with LAPACK; residual ratio; collinear digits; jacobi scaling
for rows in(12,60,200):
    J,r=lsq.random_problem(np.random.default_rng(0),rows,100,.1)
    import scipy.linalg as sl
    print('rows',rows,'LAPACK us: chol',1e3*tm(lambda:sl.cho_solve(sl.cho_factor(J.T@J),-J.T@r)),'qr',1e3*tm(lambda:(lambda q:sl.solve_triangular(q[1],-q[0].T@r))(np.linalg.qr(J))),'svd',1e3*tm(lambda:(lambda u:u[2].T@(-(u[0].T@r)/u[1]))(np.linalg.svd(J,full_matrices=False))), 'ours',[1e3*tm(lambda:f(J,r)) for f in lsq.METHODS.values()])
from nmproj.experiments import a3
for ratio in (1e-6,1e-3,.1,1.,10.):
    for kap in (1e4,1e6):
        E={m:[] for m in lsq.METHODS}; rng=np.random.default_rng(4)
        for _ in range(40):
            e=a3.errors(*lsq.random_problem(rng,60,kap,ratio))
            for m in E:E[m].append(e[m])
        print('ratio',ratio,'kappa',kap,{m:'%.1e'%np.median(v) for m,v in E.items()},'chol/qr %.1f'%(np.median(E['cholesky'])/np.median(E['qr'])))
S=list(csv.DictReader(open('../copy/results/A3/summary.csv')))
for r in S:
    if r['family']=='collinear' : print(r['level'],r['kappa_scaled'],r['method'],r['error'],r['breakdowns'])
