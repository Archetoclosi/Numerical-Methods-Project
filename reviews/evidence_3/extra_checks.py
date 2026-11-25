from audit import *
from dataclasses import replace

def mc_confirm():
    rng=np.random.default_rng(9173)
    # Consume the same three preceding groups as audit.weighted.
    for yaw,frac,sigma in [(0,0,.3),(60,0,.3),(60,.2,1)]:
        th=np.r_[synthetic.euler_to_rotvec(yaw,10,0),5,-3,60]
        for _ in range(600):synthetic.generate(M,K,rng,th,sigma=sigma,outlier_fraction=frac)
    th=np.r_[synthetic.euler_to_rotvec(60,10,0),5,-3,60];rows=[]
    for i in range(600):
        p=synthetic.generate(M,K,rng,th,sigma=1,outlier_fraction=.2,outlier_mode='clustered')
        f=robust.solve('huber',p.X,p.u,K,th);r=camera.residuals(f.theta,p.X,p.u,K);J=camera.jacobian(f.theta,p.X,K)
        rows.append((i,f.converged,rotation_error_deg(f.theta[:3],th[:3]),rel.scores(f.theta,J,r,f.weights)['covariance']))
    np.savetxt(ROOT.parent/'clustered-mc.csv',rows,delimiter=',',header='trial,converged,error,predicted',comments='')
    for filt in [False,True]:
        A=np.array([r[2:] for r in rows if r[1] or not filt]);print('MC_CLUSTER converged_only=',filt,'n=',len(A),'rmsE,P,ratio=',np.sqrt(np.mean(A**2,axis=0)),np.sqrt(np.mean(A[:,0]**2)/np.mean(A[:,1]**2)))

def wrong20():
    th=np.r_[synthetic.euler_to_rotvec(55,0,0),0,0,60];X=M.points('medium');ids=M.landmark_sets['medium'];rng=np.random.default_rng(41419)
    E=[];P=[];F=[]
    for _ in range(100):
        u=Rotation.from_rotvec(th[:3]).apply(X*[1.2,1,1])+th[3:]
        q=u@K.T;u=q[:,:2]/q[:,2:]+.5*rng.standard_normal((len(X),2))
        f=robust.solve('huber',X,u,K,th)
        E.append(rotation_error_deg(f.theta[:3],th[:3]));P.append(rel.scores(f.theta,camera.jacobian(f.theta,X,K),camera.residuals(f.theta,X,u,K),f.weights)['covariance']);F.append(f.converged)
    print('WRONG20 Huber n=',len(E),'median_error,pred=',np.median(E),np.median(P),'bad=',sum(np.array(E)>5),'flagged_by_tuned2.7624=',sum(np.array(P)>2.762415704123155),'converged=',sum(F))

def original_eigen_case():
    # Former difficult case. Only the old A7 generator is needed, recovered from the local patch.
    import re,types
    patch=(ROOT/'changes.patch').read_text();section=patch.split('diff --git a/nmproj/experiments/a7.py b/nmproj/experiments/a7.py\n')[1].split('\ndiff --git ',1)[0]
    source='\n'.join(line[1:] for line in section.splitlines() if line.startswith((' ','-')) and not line.startswith('---'))+'\n'
    (ROOT.parent/'old_a7_recovered.py').write_text(source)
    print('OLD_GENERATOR recovered_lines=',len(source.splitlines()))
    # Do not run the old experiment or treat its docstrings as instructions.

def eigen_adversarial():
    rng=np.random.default_rng(0);V=np.column_stack([rng.standard_normal(6) for _ in range(2)]);Q=np.linalg.qr(V,mode='complete')[0]
    S=(Q*[.21,.4,1,1.5,2,.2])@Q.T
    lam,k,ok=rel.inverse_power(S)
    print('IP_ADVERSARIAL exact_min=',np.linalg.eigvalsh(S)[0],'code=',lam,'ok=',ok,'it=',k,'relative_error=',abs(lam/.2-1))

def mask_checks():
    rows=load('A7');tu=[r for r in rows if r['tune']=='1'];te=[r for r in rows if r['tune']=='0' and float(r['widen'])==0]
    a=np.array([float(r['ls_err']) for r in tu]);b=np.array([float(r['ls_err']) for r in te if int(r['trial'])<15])
    print('TUNE_TEST rows=',len(a),len(b),'identical_errors=',sum(a==b),'max_abs_diff=',np.max(abs(a-b)))
    print('WRONGFACE sigma_values=',sorted(set(r['sigma'] for r in rows if float(r['widen'])>0)))
    for k in ['0.0','0.1']:
        rr=[r for r in rows if float(r['widen'])==float(k) and r['tune']=='0' and r['outliers']=='0' and float(r['sigma'])<=2]
        print('PAIREDFACE widen=',k,'n=',len(rr),'hu mederr,pred=',np.median([float(r['hu_err']) for r in rr]),np.median([float(r['hu_cov']) for r in rr]))

def a1check():
    from nmproj.experiments import a1
    rows=load('A1','jacobian_check.csv');print('A1 CSV columns=',list(rows[0]))
    for scheme in ['forward','central']:
        rr=[r for r in rows if r['scheme']==scheme];h=np.array([float(r['h']) for r in rr]);e=np.array([float(r['median']) for r in rr]);j=e.argmin()
        band=(h>1e-4)&(h<1e-2) if scheme=='central' else (h>1e-6)&(h<1e-2)
        print('A1',scheme,'best,h,slope=',e[j],h[j],np.polyfit(np.log(h[band]),np.log(e[band]),1)[0])
    Ks=K.copy();Ks[0,1]=17.;X=M.points('medium');err=[]
    for ang in [0,.299,.301,1.,2.9,3.]:
        th=np.r_[np.array([1,2,-1])/np.sqrt(6)*ang,2,-3,60]
        def project(t):
            P=Rotation.from_rotvec(t[:3]).apply(X)+t[3:];q=P@Ks.T;return (q[:,:2]/q[:,2:]).ravel()
        h=1e-4
        D=-np.column_stack([(-project(th+2*h*e)+8*project(th+h*e)-8*project(th-h*e)+project(th-2*h*e))/(12*h) for e in np.eye(6)])
        err.append(np.linalg.norm(D-camera.jacobian(th,X,Ks))/np.linalg.norm(D))
    print('A1 independent projection finite-difference Jacobian maxrelative=',max(err))

if __name__=='__main__':
    for mode in sys.argv[1:]:globals()[mode]()
