from audit import *
from nmproj.experiments import a7, a6, a4, a5

def ip():
    old=rel.inverse_power
    def instrument(S,*args,**kw):
        out=old(S,*args,**kw); ref=np.linalg.eigvalsh(S)
        print('IP eigs',ref[:3],'lambda/it',out,'relative error',out[0]/ref[0]-1)
        return out
    rel.inverse_power=instrument
    for j in ((60,False,1.,0.,21),(60,False,1.,0.,34),(90,True,1.,0.,10)):
        print('IP case',j); a7.job(j)
    rel.inverse_power=old
    R=np.genfromtxt(ROOT/'results/A7/trials.csv',delimiter=',',names=True)
    print('IP limit500',sum(R['iterations']==500))

def stats():
    def load(a,n): return list(csv.DictReader(open(ROOT/f'results/A{a}/{n}.csv')))
    def sel(rows,**kw): return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
    def med(rows,k): return np.median([float(r[k]) for r in rows])
    print('A1')
    R=load(1,'jacobian_check')
    for scheme in ('forward','central'):
        T=sel(R,scheme=scheme); h=np.array([float(r['h']) for r in T]); e=np.array([float(r['median']) for r in T])
        mask=(h> (1e-4 if scheme=='central' else 1e-6))&(h<1e-2)
        print(scheme,'best',h[e.argmin()],e.min(),'slope',np.polyfit(np.log(h[mask]),np.log(e[mask]),1)[0])
    print('A2')
    R=load(2,'trials')
    for sub,sigma in (('medium','1.0'),('large','2.0'),('small','1.0')):
        for v in ('pixel','pixel_hartley','calibrated','calibrated_hartley','sqpnp'):
            T=sel(R,subset=sub,sigma=sigma,variant=v)
            print(sub,sigma,v,'rotmed',med(T,'rot_deg'),'kapmed',med(T,'kappa'),'fail>30',np.mean([float(r['rot_deg'])>30 for r in T]))
    print('A3')
    R=load(3,'trials')
    for family in ('matrix_consistent','matrix_residual'):
        T=sel(R,family=family)
        for m in ('cholesky','qr','svd'):
            es=[]
            for lv in (100,1000,10000,100000,1000000):
                e=[float(r[m]) for r in T if float(r['level'])==lv]; es.append(np.median(np.where(np.isnan(e),np.inf,e)))
            print(family,m,'slope',np.polyfit(np.log([100,1000,10000,100000,1000000]),np.log(es),1)[0])
    for lv in (1e8,1e9):
        T=[r for r in R if r['family']=='matrix_consistent' and float(r['level'])==lv]; e=np.array([float(r['cholesky']) for r in T]); print('chol',lv,'failure',np.isnan(e).mean(),'median',np.median(np.where(np.isnan(e),np.inf,e)))
    print('A4')
    R=load(4,'basin')
    for m in solvers.SOLVERS:
        T=sel(R,sigma='1.0',angle='15',solver=m); good=sel(T,success='1')
        print(m,'at15 success',len(good)/len(T),'converged',len(sel(T,status='converged'))/len(T),'it/f/j',*[med(good,k) for k in ('iterations','n_f','n_j')],
              'at150 success',np.mean([int(r['success']) for r in sel(R,sigma='1.0',angle='150',solver=m)]))
    C=load(4,'criteria')
    for m in solvers.SOLVERS:
        for c in ('gradient','step','relative F'):
            T=sel(C,solver=m,criterion=c); fired=sel(T,fired='1')
            print('criterion',m,c,'fired',len(fired),'error med all/fired',med(T,'error_deg'),med(fired,'error_deg') if fired else None)
    O=load(4,'order')
    for kind in ('zero','noise 1 px','noise 4 px','20% outliers'):
        for m in ('gn','lm'):
            T=sel(O,kind=kind,solver=m); print('order',kind,m,'N',len(T),'median',med(T,'order'),'q05/q95',np.quantile([float(r['order']) for r in T],[.05,.95]),'ratio',med(T,'ratio'))
    print('A5')
    R=load(5,'trials')
    for mode,frac in (('scattered','0.0'),('scattered','0.05'),('scattered','0.2'),('scattered','0.3'),('scattered','0.4'),('scattered','0.5'),('clustered','0.3'),('clustered','0.4')):
        for loss in ('ls','huber','tukey','ransac'):
            for start in (('near','dlt') if loss!='ransac' else ('none',)):
                T=sel(R,mode=mode,fraction=frac,loss=loss,start=start)
                print(mode,frac,loss,start,'rot/it/fail/converged',med(T,'rot_deg'),med(T,'iterations'),np.mean([float(r['rot_deg'])>5 for r in T]),np.mean([int(r['converged']) for r in T]))
    print('A6')
    R=load(6,'frames')
    for sub,v,gap,after in (('medium','20','0','0'),('medium','600','0','0'),('small','60','0','0'),('medium','200','0','0'),('medium','200','1','1')):
        for start in ('warm','dlt','fixed'):
            T=sel(R,subset=sub,speed=v,gaps=gap,after_gap=after,start=start)
            print(sub,v,gap,after,start,'mean it/fail',np.mean([float(r['iterations']) for r in T]),np.mean([float(r['failed']) for r in T]))
    print('A6 fixed all failures',sum(int(r['failed']) for r in sel(R,start='fixed')))
    print('A6 warm after gaps all failures',sum(int(r['failed']) for r in sel(R,start='warm',after_gap='1')))

def a2_a1():
    rng=np.random.default_rng(929)
    for variant in dlt.VARIANTS:
        e=[]
        for _ in range(20):
            p=synthetic.generate(M,K,rng,sigma=1)
            # Independent normalized DLT with LAPACK, not nmproj's A or SVD.
            x=np.c_[p.u,np.ones(len(p.X))]
            if variant.startswith('calibrated'): x=x@np.linalg.inv(K).T
            x=x[:,:2]/x[:,2,None]; Xh=np.c_[p.X,np.ones(len(p.X))]
            T,S=np.eye(3),np.eye(4)
            if variant.endswith('hartley'):
                def norm(P):
                    c=P.mean(0); s=np.sqrt(P.shape[1])/np.linalg.norm(P-c,axis=1).mean()
                    Q=np.eye(P.shape[1]+1); Q[:-1,:-1]*=s; Q[:-1,-1]=-s*c; return Q
                T,S=norm(x),norm(p.X); xh=np.c_[x,np.ones(len(x))]@T.T; x=xh[:,:2]; Xh=Xh@S.T
            A=np.array([row for H,(u,v) in zip(Xh,x) for row in (np.r_[H,np.zeros(4),-u*H],np.r_[np.zeros(4),H,-v*H])])
            P=np.linalg.solve(T,np.linalg.svd(A,full_matrices=False)[2][-1].reshape(3,4)@S)
            if not variant.startswith('calibrated'): P=np.linalg.solve(K,P)
            if np.mean(np.c_[p.X,np.ones(len(p.X))]@P[2])<0: P=-P
            U,sv,Vt=np.linalg.svd(P[:,:3]); R=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
            t=np.r_[Rot.from_matrix(R).as_rotvec(),P[:,3]/np.mean(sv)]
            own=dlt.solve(p.X,p.u,K,variant)
            e.append(angle(t,own.theta))
        print('independent DLT',variant,'maxdeg',max(e))
    p=synthetic.generate(M,K,np.random.default_rng(5),sigma=1)
    E=dlt.solve(p.X,p.u,K,'pixel_hartley'); print('DLT sigma12',E.singular_values[-1],'sigma11',E.singular_values[-2],
            'actualcond',np.linalg.cond(E.A),'reportedcond',E.kappa)
    errs=[]
    Ks=K.copy(); Ks[0,1]=17
    for a in (0,1e-9,.299,.301,1.5,3.0):
        t=np.r_[a*np.array([2,1,-2])/3,3,-2,60]
        J=jac(t,M.points('medium'),np.zeros((30,2)),Ks)
        errs.append(np.linalg.norm(J-camera.jacobian(t,M.points('medium'),Ks))/np.linalg.norm(J))
    print('independent projection/jac maxerr including skew',max(errs))

def sensitivity():
    # Regenerate the worst IP case and independently show model-shape bias.
    X=M.points('medium'); rng=np.random.default_rng(54321)
    t=np.r_[Rot.from_euler('xyz',[10,-55,0],degrees=True).as_rotvec(),0,0,60]
    for stretch in (1.15,1.2):
        E=[]; P=[]
        for _ in range(100):
            u=proj(t,X*[stretch,1,1],K)+.5*rng.normal(size=(len(X),2)); fit=ref_fit(t,X,u,K)
            C=2*fit.cost/(u.size-6)*np.linalg.inv(jac(fit.x,X,u,K).T@jac(fit.x,X,u,K))
            E.append(angle(fit.x,t)); P.append(np.degrees(np.sqrt(np.trace(C[:3,:3]))))
        print('shape stretch',stretch,'median err/pred',np.median(E),np.median(P),'bad%',np.mean(np.array(E)>5),'flag%',np.mean(np.array(P)>2.5))
    # Radial Huber sensitivity on the same observations and same starts.
    old=robust.weights
    for mode in ('scattered','clustered'):
        for sigma in (.5,2.):
            errors={name:[] for name in ('ls','huber1.0','huber1.345','huber2.0')}
            for seed in range(20):
                rng=np.random.default_rng([777,seed]); t=synthetic.sample_pose(rng,yaw=60)
                p=synthetic.generate(M,K,rng,t,sigma=sigma,outlier_fraction=.2,outlier_mode=mode)
                t0=solvers.perturb(t,rng,10)
                for name in errors:
                    c=float(name[5:]) if name.startswith('huber') else None
                    if c:
                        robust.weights=lambda loss,d,s,c=c:np.minimum(1,c*s/np.maximum(d,1e-300)) if loss=='huber' else old(loss,d,s)
                    fit=robust.solve('huber' if c else 'ls',p.X,p.u,K,t0)
                    errors[name].append(angle(fit.theta,t))
            robust.weights=old
            print('ROBUST sensitivity',mode,sigma,{n:round(float(np.median(e)),4) for n,e in errors.items()})
    # A4 change the common precision target, same starts and cap for all methods.
    for tol in (1e-4,1e-8):
        I={m:[] for m in solvers.SOLVERS}; E={m:[] for m in solvers.SOLVERS}
        for seed in range(10):
            rng=np.random.default_rng([20261128,seed]); p=synthetic.generate(M,K,rng,sigma=1)
            t0=solvers.perturb(p.theta,rng,15); rr=ref_fit(t0,p.X,p.u,K)
            for name in I:
                fit=solvers.solve(name,p.X,p.u,K,t0,tol=tol,max_iter=1000); I[name].append(fit.iterations); E[name].append(angle(fit.theta,rr.x))
        print('A4 tolerance',tol,'median iterations',{m:np.median(v) for m,v in I.items()},'max angle',{m:max(v) for m,v in E.items()})

def remaining():
    for shrink in (None,.1,.01):
        vals=[a4.shrink_job((shrink,t))[1] for t in range(100)]
        print('A4 LM shrink',shrink,'order median',np.nanmedian(vals))
    # Reproduce complete individual A5 jobs and A6 trajectories against CSV,
    # excluding the non-reproducible wall-clock fields.
    old=list(csv.DictReader(open(ROOT/'results/A5/trials.csv')))
    for job in (('scattered',.2,0),('clustered',.3,0),('clustered',.4,1)):
        rows=a5.job(job); dif=[]
        for row in rows:
            ref=next(r for r in old if (r['mode'],float(r['fraction']),int(r['trial']),r['start'],r['loss'])==row[:5])
            dif.append(abs(float(ref['rot_deg'])-row[5]))
        print('A5 reexecute',job,'max error difference',max(dif))
    old=list(csv.DictReader(open(ROOT/'results/A6/frames.csv')))
    for job in (('medium',20,False,0),('small',60,False,0),('medium',200,True,0)):
        rows=a6.job(job); dif=[]
        for row in rows:
            ref=next(r for r in old if (r['subset'],float(r['speed']),int(r['gaps']),int(r['trial']),r['start'],int(r['after_gap']),int(r['frame']))==row[:7])
            dif.append(max(abs(float(ref['iterations'])-row[7]),abs(float(ref['evaluations'])-row[8]),abs(float(ref['failed'])-row[9])))
        print('A6 reexecute',job,'rows',len(rows),'max iterations/evals/fail difference',max(dif))
    p=synthetic.generate(M,K,np.random.default_rng(3)); t0=np.r_[p.theta[:3],0,0,-60]
    for loss in ('ls','huber','tukey'):
        r=robust.solve(loss,p.X,p.u,K,t0)
        print('IRLS invalid start',loss,'converged/passes/it/minDepth/cost',r.converged,r.passes,r.iterations,
              camera.transform(r.theta,p.X)[:,2].min(),solvers.Objective(p.X,p.u,K).value(r.theta))

def timing():
    from nmproj.methods import linalg
    R=np.genfromtxt(ROOT/'results/A7/trials.csv',delimiter=',',names=True)
    rng=np.random.default_rng(314159); idx=rng.choice(len(R),100,replace=False)
    mats=[]; original=rel.scores
    def capture(J,r): mats.append(J/np.linalg.norm(J,axis=0)); return original(J,r)
    rel.scores=capture
    try:
        for v in R[idx]: a7.job((int(v['yaw']),bool(v['visible_only']),float(v['sigma']),float(v['outliers']),int(v['trial'])))
    finally: rel.scores=original
    vals=[]
    for J in mats:
        S=J.T@J; ts=[]
        for fn in (lambda:rel.inverse_power(S), lambda:linalg.svd(J)):
            times=[]
            for _ in range(5):
                t=time.perf_counter(); fn(); times.append((time.perf_counter()-t)*1e6)
            ts.append(np.median(times))
        vals.append([*ts,rel.inverse_power(S)[1]])
    print('A7 timing 100 representative cases median us inverse/SVD/it',np.median(vals,axis=0),
          'ratio of median times',np.median(np.array(vals)[:,1])/np.median(np.array(vals)[:,0]))

if __name__=='__main__':
    for name in sys.argv[1:]: print('\n###',name,flush=True); globals()[name](); sys.stdout.flush()
