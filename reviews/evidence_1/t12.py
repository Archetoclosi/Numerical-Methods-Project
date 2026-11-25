from ind import *
import matplotlib
# A6 wall time with LAPACK DLT
from nmproj.experiments import a6; from nmproj.methods import dlt
def go(tag):
  for sp in (20,60,200,600):
    tm={s:[] for s in a6.STYLE}
    for tr in range(2):
        for r in a6.job(("medium",sp,False,1000+tr)): tm[r[4]].append(r[-1])
    print(tag,sp,{s:round(float(np.median(v)),3) for s,v in tm.items()})
go('ours'); dlt.linalg.svd=lambda A:np.linalg.svd(A,full_matrices=False); go('LAPACK svd')
# the DLT via eigen of A^T A 12x12 is another cheap variant
