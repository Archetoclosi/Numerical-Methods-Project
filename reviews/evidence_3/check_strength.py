from collections import defaultdict
import numpy as np
from nmproj.experiments import a7

cell=dict(auc=.9,bad=10,n=100,caught=.1,rejected=.6,predicted=1,median=2)
d=dict(ST=defaultdict(lambda:cell),single=defaultdict(lambda:.8),thr={},
       T={'Our Jacobi SVD':4.,'Inverse power, 2 starts':400.,'LAPACK eigvalsh (reference)':4.},
       it=23.,err=np.array([1e-7]),gpos=0.,cal={},
       kd=defaultdict(lambda:(0.,[-.05,.05])),med=lambda *args:4.)
t,v,ok=a7.claims(d)[8]
print('Synthetic input for the check, NOT experimental data: SVD=4us, inverse=400us')
print(t.format(**v));print('holds=',ok)
