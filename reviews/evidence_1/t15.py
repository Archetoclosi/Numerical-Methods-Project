from ind import *
it=[];lam=[]
for i in range(300):
    rng=np.random.default_rng(i); th=synthetic.sample_pose(rng)
    for tag,x in(('off',th),('on',np.r_[th[:3],0,0,th[5]])):
        p=synthetic.generate(M,K,np.random.default_rng(i),x,'medium',False,0.); J=camera.jacobian(x,p.X,K);J/=np.linalg.norm(J,axis=0);it.append((tag,rel.inverse_power(J.T@J)[1]))
for t in('off','on'): print(t,np.median([k for a,k in it if a==t]))
