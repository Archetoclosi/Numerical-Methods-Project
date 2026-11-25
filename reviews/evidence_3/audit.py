import sys, json, csv, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, minimize
from scipy.stats import mannwhitneyu
from nmproj.methods import reliability as rel, robust, solvers, dlt, linalg
from nmproj.problems import camera, face_model, synthetic
from nmproj.problems.metrics import rotation_error_deg
from nmproj.experiments import a7, a4, a5, a6

ROOT=Path('/tmp/nm-review2-ju9kw_xt/repo')
M=face_model.load(); K=camera.default_intrinsics()

def load(step, name='trials.csv'):
    with (ROOT/'results'/step/name).open() as f:
        return list(csv.DictReader(f))

def previous():
    class Quad:
        def f(self,x):return float(x@x/2),x
        def grad(self,x,r):return x
    for a0,budget in [(1e-8,1),(1e-20,25)]:
        out=solvers.wolfe(Quad(),np.ones(1),.5,np.ones(1),-np.ones(1),a0,max_eval=budget)
        print('WOLFE',a0,budget,'step,curvature_ratio,satisfied=',out[0],abs(out[2][0]),out[3])
    rng=np.random.default_rng(3); p=synthetic.generate(M,K,rng)
    bad=p.theta.copy();bad[3:]=[0,0,-60]
    for loss in ['ls','huber','tukey']:
        r=robust.solve(loss,p.X,p.u,K,bad)
        print('IRLS',loss,'converged=',r.converged,'iterations=',r.iterations)
    p=synthetic.generate(M,K,np.random.default_rng(5),sigma=1)
    e=dlt.solve(p.X,p.u,K,'pixel_hartley'); s=np.linalg.svd(e.A,compute_uv=False)
    print('DLT sigma12,sigma11,ordinary_cond,reported=',s[-1],s[-2],s[0]/s[-1],e.kappa)
    for yaw in [0,90,170]:
        th=np.r_[synthetic.euler_to_rotvec(yaw,10,0),5,-3,60]
        X=M.points('medium');J=camera.jacobian(th,X,K)
        # Independent SO(3) differential, evaluated by SciPy rotations.
        h=1e-6; R=Rotation.from_rotvec(th[:3])
        Q=np.column_stack([((R.inv()*Rotation.from_rotvec(th[:3]+h*e)).as_rotvec()-(R.inv()*Rotation.from_rotvec(th[:3]-h*e)).as_rotvec())/(2*h) for e in np.eye(3)])
        C=np.linalg.inv(J.T@J)
        ref=np.degrees(.2*np.sqrt(np.trace(Q@C[:3,:3]@Q.T)))
        res=np.full(60,.2*np.sqrt(54/60)); out=rel.scores(th,J,res)['covariance']
        print('SO3',yaw,'code=',out,'independent=',ref,'ratio=',out/ref)

def weighted():
    th=np.r_[synthetic.euler_to_rotvec(60,10,0),5,-3,60];X=M.points('medium')
    J=camera.jacobian(th,X,K); w=np.r_[np.full(15,.05),np.ones(15)];W=np.repeat(w,2)
    A=J.T@(W[:,None]*J); Ai=np.linalg.inv(A)
    C=Ai@(J.T@(W[:,None]**2*J))@Ai
    _,b,c=camera._coefficients(th[:3]);V=camera.skew(th[:3]);Q=np.eye(3)-b*V+c*V@V
    exact=np.degrees(np.sqrt(np.trace(Q@C[:3,:3]@Q.T)))
    r=np.full(60,1/1.4826)
    print('FIXED_WEIGHTS exact iid_sigma1=',exact,'code=',rel.scores(th,J,r,w)['covariance'])
    print('WEIGHT_RESCALE code(w),code(w/4)=',rel.scores(th,J,r,w)['covariance'],rel.scores(th,J,r,w/4)['covariance'])
    rng=np.random.default_rng(9173); n=600
    for yaw,frac,mode,sigma in [(0,0,'scattered',.3),(60,0,'scattered',.3),(60,.2,'scattered',1),(60,.2,'clustered',1)]:
        th=np.r_[synthetic.euler_to_rotvec(yaw,10,0),5,-3,60]
        E=[];P=[];S=[];OK=0
        for i in range(n):
            p=synthetic.generate(M,K,rng,th,sigma=sigma,outlier_fraction=frac,outlier_mode=mode)
            fit=robust.solve('huber',p.X,p.u,K,th)
            rr=camera.residuals(fit.theta,p.X,p.u,K);JJ=camera.jacobian(fit.theta,p.X,K)
            pred=rel.scores(fit.theta,JJ,rr,fit.weights)
            E.append(rotation_error_deg(fit.theta[:3],th[:3]));P.append(pred['covariance']);S.append(pred['noise']);OK+=fit.converged
        E=np.array(E);P=np.array(P)
        rngb=np.random.default_rng(62);boot=[]
        for _ in range(1000):
            ids=rngb.integers(n,size=n);boot.append(np.sqrt(np.mean(E[ids]**2)/np.mean(P[ids]**2)))
        print('HUBER_MC',yaw,frac,mode,'n=',n,'converged=',OK,'rms_error=',np.sqrt(np.mean(E**2)),'rms_pred=',np.sqrt(np.mean(P**2)),
              'rms_ratio=',np.sqrt(np.mean(E**2)/np.mean(P**2)),'CI=',np.quantile(boot,[.025,.975]),'rms_standardized=',np.sqrt(np.mean((E/P)**2)),
              'median_scale/sigma=',np.median(S)/sigma,flush=True)

def stats7():
    rows=load('A7');c={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}
    test=c['tune']==0;exact=c['widen']==0;o=c['outliers']
    G={'clean':test&exact&(o==0),'scattered':test&exact&(o==1),'clustered':test&exact&(o==2),
       'widen5':test&(c['widen']==.05),'widen10':test&(c['widen']==.1)}
    G.update({f'clean{s}':G['clean']&(c['sigma']==s) for s in a7.SIGMAS})
    print('ROWS=',len(rows),'tune=',int((~test).sum()),'test=',int(test.sum()))
    thr={}
    for f in ['ls','hu']:
        err=c[f+'_err'];score=c[f+'_cov'];bad=err>5;m=~test
        thr[f]=np.quantile(score[m&bad],.05)
        print('THR',f,thr[f],'tune_bad=',int((m&bad).sum()),'caught=',np.mean(score[m&bad]>thr[f]))
        for g,m in G.items():
            b=bad[m];v=score[m];flag=v>thr[f]
            auc=mannwhitneyu(v[b],v[~b]).statistic/(b.sum()*(~b).sum()) if b.any() and (~b).any() else np.nan
            ci=a7.bootstrap(lambda i:rel.auc(v[i],b[i]),c['trial'][m]) if min(b.sum(),(~b).sum())>=10 else [np.nan,np.nan]
            print('GROUP',f,g,'n,bad=',len(b),int(b.sum()),'auc=',auc,'ci=',ci,'caught=',np.mean(flag[b]) if b.any() else np.nan,
                  'reject=',np.mean(flag[~b]) if (~b).any() else np.nan,'med_err,pred=',np.median(err[m]),np.median(v),
                  'rms_standardized=',np.sqrt(np.mean((err[m]/v)**2)))
    for g in ['clean','scattered','clustered','clean2.0','clean4.0']:
        m=G[g];b=c['ls_err'][m]>5
        for n in a7.SCORES:
            v=a7.oriented(n,c['ls_cov'] if n=='covariance' else c[n])[m]
            ref=mannwhitneyu(v[b],v[~b]).statistic/(b.sum()*(~b).sum()) if b.any() and (~b).any() else np.nan
            print('SCORE',g,n,ref,'delta=',rel.auc(v,b)-ref)
    for s in [2.,4.]:
        m=G[f'clean{s}'];v=c['kappa_raw'][m];w=c['kappa_scaled'][m];b=c['ls_err'][m]>5
        fn=lambda i:rel.auc(v[i],b[i])-rel.auc(w[i],b[i])
        print('KAPPA_DIFF',s,fn(np.arange(len(v))),a7.bootstrap(fn,c['trial'][m]))
    print('IP all relative median,p95,max=',np.quantile(abs(c['ip']/c['sigma_min']**2-1),[.5,.95,1]),'not_ok=',int((c['ip_ok']==0).sum()),
          'median_perstart=',np.median(c['ip_iterations'])/2,'gersh_positive=',int((c['gershgorin_low']>0).sum()))
    for y in [0,90]:
        for vis in [0,1]:
            m=G['clean']&(c['yaw']==y)&(c['visible_only']==vis)
            print('YAW',y,vis,'kappa=',np.median(c['kappa_scaled'][m]))

def spectral():
    rows=load('A7');rng=np.random.default_rng(1731);ids=rng.choice(len(rows),100,replace=False)
    times={k:[] for k in ['ip','svd','lapack']};errs=[];its=[];oks=[];matches=[]
    for idx in ids:
        row=rows[idx]
        tune,yaw,vis,sigma,out,widen,trial=[float(row[k]) for k in ['tune','yaw','visible_only','sigma','outliers','widen','trial']]
        rngj=np.random.default_rng([a7.SEED,int(tune),int(yaw),int(trial)])
        z=rngj.uniform(40,100)
        th=np.r_[synthetic.euler_to_rotvec(yaw*rngj.choice([-1,1]),rngj.uniform(-30,30),rngj.uniform(-20,20)),z*rngj.uniform(-.15,.15),z*rngj.uniform(-.1,.1),z]
        from dataclasses import replace
        subj=replace(M,vertices=M.vertices*[1+widen,1,1]);frac,mode=list(a7.OUTLIERS.values())[int(out)]
        p=synthetic.generate(subj,K,rngj,th,'medium',bool(vis),sigma,frac,mode)
        X=M.vertices[p.ids];t0=solvers.perturb(th,rngj,10)
        fit=solvers.solve('lm',X,p.u,K,t0);J=camera.jacobian(fit.theta,X,K);Js=J/np.linalg.norm(J,axis=0);S=Js.T@Js
        ip,k,ok=rel.inverse_power(S);ref=np.linalg.eigvalsh(S)[0]
        errs.append(abs(ip/ref-1));its.append(k/2);oks.append(ok);matches.append(abs(ip/float(row['ip'])-1))
        for name,fn in [('ip',lambda:rel.inverse_power(Js.T@Js)),('svd',lambda:linalg.svd(Js)),('lapack',lambda:np.linalg.eigvalsh(Js.T@Js))]:
            t=time.perf_counter()
            for _ in range(3):fn()
            times[name].append((time.perf_counter()-t)*1e6/3)
    print('SPECTRAL_REPLAY n=',len(ids),'max_saved_delta=',max(matches),'err_median,max=',np.median(errs),max(errs),'ok=',sum(oks),'it_perstart=',np.median(its))
    print('TIMING_FULL_SAMPLE median_us=',{k:float(np.median(v)) for k,v in times.items()},'svd/ip=',np.median(times['svd'])/np.median(times['ip']))
    # Show the limited certificate: the residual certifies some eigenpair, not its index.
    rng=np.random.default_rng(0);V=np.column_stack([rng.standard_normal(6) for _ in range(2)])
    Q=np.linalg.qr(V,mode='complete')[0]
    # Both default starts live in span(Q0,Q1), orthogonal to the smallest eigenvector Q5.
    ev=np.array([.21,.4,1,1.5,2,.2]);S=(Q*ev)@Q.T
    ip,k,ok=rel.inverse_power(S)
    print('IP_ADVERSARIAL lam=',ip,'ref=',np.linalg.eigvalsh(S)[0],'ok=',ok,'relative_error=',abs(ip/.2-1))

if __name__=='__main__':
    for mode in sys.argv[1:]:globals()[mode]()
