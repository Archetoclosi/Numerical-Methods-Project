from ind import *
# good-rejected under outliers when threshold is re-tuned: best achievable
import csv
R=list(csv.DictReader(open('../copy/results/A7/trials.csv'))); c={k:np.array([float(r[k]) for r in R]) for k in R[0]}
b=c['rot_deg']>5; m=c['outliers']>0
print('outlier group, covariance percentiles 0,1,50',np.percentile(c['covariance'][m],[0,1,50]))
for thr in (2.5,5,8,12): print(thr,'caught',np.mean(c['covariance'][m&b]>thr),'good rejected',np.mean(c['covariance'][m&~b]>thr))
