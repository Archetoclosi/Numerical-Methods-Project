import numpy as np
from nmproj.experiments import a4
from nmproj.methods import solvers
from nmproj.problems import synthetic
miss=0;steps=0
for trial in range(100):
 rng=np.random.default_rng([a4.SEED,trial]);p=synthetic.generate(a4.MODEL,a4.K,rng,sigma=1);t0=solvers.perturb(p.theta,rng,15)
 for name in ['gd','fr','pr']:
  r=solvers.solve(name,p.X,p.u,a4.K,t0);miss+=r.wolfe_missed;steps+=r.iterations
print('A4 published sigma1 angle15: fits=300 steps=',steps,'fallbacks=',miss)
