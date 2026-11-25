import numpy as np
from nmproj.methods import reliability as rel,solvers
from nmproj.problems import face_model,camera,synthetic
M=face_model.load();K=camera.default_intrinsics();rng=np.random.default_rng([20261201,60,21])
th=np.r_[synthetic.euler_to_rotvec(60*rng.choice([-1,1]),rng.uniform(-30,30),rng.uniform(-20,20)),0,0,rng.uniform(40,100)]
p=synthetic.generate(M,K,rng,th,'medium',False,1,0);r=solvers.solve('lm',p.X,p.u,K,solvers.perturb(th,rng,10));J=camera.jacobian(r.theta,p.X,K);J=J/np.linalg.norm(J,axis=0);S=J.T@J
l,k,ok=rel.inverse_power(S);ref=np.linalg.eigvalsh(S)[0]
print('OLD_CASE lambda_min=',ref,'result=',l,'relative_error=',abs(l/ref-1),'iterations=',k,'ok=',ok)
