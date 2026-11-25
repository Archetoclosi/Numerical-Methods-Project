from ind import *
import csv
R=list(csv.DictReader(open('../copy/results/A7/trials.csv')))
c={k:np.array([float(r[k]) for r in R]) for k in R[0]}
bad=c['rot_deg']>5; fl=c['covariance']>2.5
def show(n,m,f=fl):
    print(f'{n:28s} n={m.sum()} bad={bad[m].sum()} caught={f[m&bad].mean() if (m&bad).any() else np.nan:.3f} good rejected={f[m&~bad].mean() if (m&~bad).any() else np.nan:.3f} precision={bad[m&f].mean() if (m&f).any() else np.nan:.3f}')
show('all',bad>=0); show('no outliers',c['outliers']==0); show('outliers',c['outliers']>0)
for s in (.5,1,2,4): show(f'no out sigma {s}',(c['outliers']==0)&(c['sigma']==s)); 
for s in (.5,1,2,4): show(f'out sigma {s}',(c['outliers']>0)&(c['sigma']==s))
for n in ('covariance','noise'):
    print('AUC of',n,'for detecting OUTLIER PRESENCE:',rel.auc(c[n],c['outliers']>0))
print('AUC of noise>const: noise threshold 10px vs outliers', np.mean((c['noise']>8)==(c['outliers']>0)))
print('trivial detector: "outliers present" as score, AUC for bad',rel.auc(c['outliers'],bad))
# thresholds on bad definition
for B in (2,3,5,8,10):
    b=c['rot_deg']>B
    print('BAD',B,{n:round(rel.auc((-1 if n in('eye','sigma_min') else 1)*c[n],b),3) for n in('covariance','noise','kappa_scaled','eye')},'no outl',round(rel.auc(c['covariance'][c['outliers']==0],b[c['outliers']==0]),3),'outl',round(rel.auc(c['covariance'][c['outliers']>0],b[c['outliers']>0]),3), 'bad%',b.mean())
# bootstrap 9 bad
m=(c['outliers']==0)&(c['sigma']==2); idx=np.where(m)[0]; rng=np.random.default_rng(0)
pos=idx[bad[idx]];neg=idx[~bad[idx]];D=[]
def boot(a,b,pos,neg):
    D=[]
    for _ in range(2000):
        i=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]; D.append(rel.auc(c[a][i],bad[i])-rel.auc(c[b][i],bad[i]))
    return np.percentile(D,[2.5,97.5])
print('raw-scaled 2px',boot('kappa_raw','kappa_scaled',pos,neg))
m=(c['outliers']==0)&(c['sigma']==4); idx=np.where(m)[0]; print('scaled-raw 4px',boot('kappa_scaled','kappa_raw',idx[bad[idx]],idx[~bad[idx]]))
idx=np.arange(len(bad)); print('cov-noise all',boot('covariance','noise',idx[bad],idx[~bad]))
# calibration per condition
cl=c['outliers']==0
q=c['rot_deg']/c['covariance']
for y in (0,30,60,90): 
  for v in (0,1): print('calib yaw',y,'vis',v,round(np.sqrt(np.mean(q[cl&(c['yaw']==y)&(c['visible_only']==v)]**2)),3))
print('calib with outliers', np.sqrt(np.mean(q[~cl]**2)))
print('actual angle same trial at yaw0: visible vs all identical? covariance>2.5 frac of outlier cases',fl[~cl].mean())
print('inverse power: err vs tol 1e-8, median', np.median(abs(c['inverse_power']/c['svd_squared']-1)),'>1e-8:',np.mean(abs(c['inverse_power']/c['svd_squared']-1)>1e-8),'maxit hit',np.mean(c['iterations']>=500),c['iterations'].max(), 'iters by lambda ratio')
print('under 20 iters',np.mean(c['iterations']<20))
print('eye width: share z; corr', )
