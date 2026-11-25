from ind import *
from nmproj.methods import reliability as rel
# inverse power: after the stop, error vs tol and true eigen-ratio; is float 1/mu ok?
e=[];c=0
for i in range(300):
    rng=np.random.default_rng(i); p=synthetic.generate(M,K,rng,sigma=1.); J=camera.jacobian(p.theta,p.X,K);J/=np.linalg.norm(J,axis=0);S=J.T@J
    l,k=rel.inverse_power(S); w=np.linalg.eigvalsh(S); e.append((abs(l/w[0]-1),k,w[0]/w[1]))
e=np.array(e); print('err median %.1e max %.1e; l1/l2 median %.2f; corr(iter, pred iter)'%(np.median(e[:,0]),e[:,0].max(),np.median(e[:,2])), np.corrcoef(e[:,1],np.log(1e-8)/(2*np.log(e[:,2])))[0,1], np.median(np.log(1e-8)/(2*np.log(e[:,2]))), np.median(e[:,1]))
# gershgorin: hopeless? radius of scaled JTJ off-diag
# efficiency of 1.345 with 2D norms: fraction downweighted in gaussian data
d=np.linalg.norm(np.random.default_rng(0).standard_normal((10**6,2)),axis=1); print('weights<1 on clean 2D data',np.mean(d>1.345),'1D',2*(1-__import__('scipy.stats').stats.norm.cdf(1.345)))
