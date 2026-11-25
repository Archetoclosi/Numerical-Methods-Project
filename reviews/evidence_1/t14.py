from ind import *
for off in (False,True):
  for allyaw in (False,True):
    it=[];g=[];ks=[]
    for y in range(0,91,10):
      for vis in (False,True):
       for t in range(40):
        rng=np.random.default_rng([20261201,y,t]); z=None
        th=np.r_[synthetic.euler_to_rotvec(y*rng.choice([-1,1]),rng.uniform(-30,30),rng.uniform(-20,20)),0,0,rng.uniform(40,100)]
        if off: th[3]=th[5]*rng.uniform(-.15,.15); th[4]=th[5]*rng.uniform(-.1,.1)
        p=synthetic.generate(M,K,rng,th,'medium',vis,1.0); J=camera.jacobian(th,p.X,K); J=J/np.linalg.norm(J,axis=0); S=J.T@J
        w=np.linalg.eigvalsh(S); it.append(rel.inverse_power(S)[1]); g.append(w[0]/w[1])
    print('off-axis',off,'median iters',np.median(it),'<20',np.mean(np.array(it)<20),'l1/l2 median %.2f'%np.median(g)); break
