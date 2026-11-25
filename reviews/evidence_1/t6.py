from ind import *
from nmproj.experiments import a4
# criteria: rel F with matched tolerances
from multiprocessing import Pool
def job(a):
    t,tol=a; a4.CRITERIA.update({'relative F':tol}); return a4.criteria_job(t)
if __name__=='__main__':
    for tol in (1e-6,1e-9,1e-12):
        with Pool() as P: R=[x for y in P.map(job,[(t,tol) for t in range(60)],chunksize=5) for x in y]
        for n in('gd','pr','adam','gn'):
            print(tol,n,{c:('%.1e'%np.median([r[5] for r in R if r[1]==n and r[2]==c]), int(np.median([r[4] for r in R if r[1]==n and r[2]==c])), np.mean([r[3] for r in R if r[1]==n and r[2]==c])) for c in('gradient','relative F')})
