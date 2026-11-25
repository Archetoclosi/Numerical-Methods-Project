from audit import *
from multiprocessing import Pool

def table(step):
    d=json.loads((ROOT/'results'/step/'report.json').read_text())
    print('SAVED',step,'claims=',len(d['claims']),'recommendation=',d['recommendation'])
    return d

def a2check():
    R=load('A2')
    def v(sub,sig,name,col):return np.array([float(r[col]) for r in R if r['subset']==sub and float(r['sigma'])==sig and r['variant']==name])
    print('A2 kappa',*[np.median(v('medium',1,x,'kappa')) for x in ['pixel','pixel_hartley']])
    print('A2 rotation30px1',*[np.median(v('medium',1,x,'rot_deg')) for x in ['pixel','pixel_hartley']])
    print('A2 translation30px4',*[np.median(v('medium',4,x,'t_rel')) for x in ['pixel','pixel_hartley']])
    print('A2 rotation100px2',*[np.median(v('large',2,x,'rot_deg')) for x in ['pixel','pixel_hartley','calibrated']])
    print('A2 failures6px1',*[np.mean(v('small',1,x,'rot_deg')>30) for x in ['pixel_hartley','sqpnp']])
    for r in load('A2','noise_free.csv'):
        if r['subset']=='medium' and r['variant'] in ['pixel','pixel_hartley']:print('A2 NOISEFREE',r)

def a3check():
    from nmproj.experiments import a3
    R=load('A3')
    def vals(f,l,m):return np.array([float(r[m]) for r in R if r['family']==f and np.isclose(float(r['level']),l,rtol=1e-9,atol=0)])
    def med(f,l,m):
        v=vals(f,l,m);return np.median(np.where(np.isnan(v),np.inf,v))
    for f in ['matrix_consistent','matrix_residual']:
        for m in a3.STYLE:
            levels=[1e2,1e3,1e4,1e5,1e6];print('A3 slope',f,m,np.polyfit(np.log(levels),np.log([med(f,x,m) for x in levels]),1)[0])
    print('A3 k1e6 advantage QR,SVD',*[med('matrix_residual',1e6,'cholesky')/med('matrix_residual',1e6,m) for m in ['qr','svd']])
    for l in [1e8,1e9]:print('A3 breakdown,error',l,np.isnan(vals('matrix_consistent',l,'cholesky')).mean(),med('matrix_consistent',l,'cholesky'))
    tel=[r for r in R if r['family']=='telephoto' and float(r['level'])==1e8]
    print('A3 telephoto',*[np.median([float(r[k]) for r in tel]) for k in ['kappa','kappa_scaled','cholesky']])
    for f in [.000001,1.]:
        rr=[r for r in R if r['family']=='collinear' and np.isclose(float(r['level']),f,rtol=1e-9,atol=0)]
        print('A3 line',f,'kappa scaled=',np.median([float(r['kappa_scaled']) for r in rr]),'errors=',{m:np.median([float(r[m]) for r in rr]) for m in a3.STYLE})
    print('A3 maximum pose median',max(med('poses',s,m) for s in [0,1,4] for m in a3.STYLE))
    for ratio in [1e-6,10.]:
        rng=np.random.default_rng(a3.SEED+2);e=[a3.errors(*a3.lsq.random_problem(rng,60,1e6,ratio)) for _ in range(a3.TRIALS)]
        md={m:np.median([v[m] for v in e]) for m in a3.STYLE};print('A3 RERUN residual',ratio,'advantage=',md['cholesky']/md['qr'])
    sr={m:[] for m in a3.STYLE};rng=np.random.default_rng(a3.SEED+1)
    for _ in range(a3.TRIALS):
        p=synthetic.telephoto(M,rng,depth=0,distance=1e6);th=a3._start(p,rng);J=camera.jacobian(th,p.X,p.K);r=camera.residuals(th,p.X,p.u,p.K)
        raw=a3.errors(J,r);scaled=a3.errors(J/np.linalg.norm(J,axis=0),r)
        for m in sr:sr[m].append([raw[m],scaled[m]])
    print('A3 RERUN scaling ratios=',{m:float(np.median(v,axis=0)[0]/np.median(v,axis=0)[1]) for m,v in sr.items()})

def a4check():
    R=load('A4','basin.csv');O=load('A4','order.csv');A=load('A4','ablation.csv');C=load('A4','criteria.csv')
    for m in a4.STYLE:
        r=[x for x in R if x['solver']==m and float(x['sigma'])==1 and int(x['angle'])==15];succ=[x for x in r if int(x['success'])]
        print('A4 cost15',m,'success=',np.mean([int(x['success']) for x in r]),'converged=',np.mean([x['status']=='converged' for x in r]),
              'it,nf,nj=',*[np.median([int(x[k]) for x in succ]) for k in ['iterations','n_f','n_j']])
        for kind in ['zero','noise 1 px','noise 4 px','20% outliers']:
            o=[x for x in O if x['solver']==m and x['kind']==kind]
            print('A4 order',m,kind,*[np.nanmedian([float(x[k]) for x in o]) for k in ['order','ratio']])
        for a in [120,150]:
            r=[x for x in R if x['solver']==m and float(x['sigma'])==1 and int(x['angle'])==a]
            print('A4 basin',m,a,np.mean([int(x['success']) for x in r]))
        if m in ['gd','fr','pr','adam']:
            for sc in ['True','False']:
                rr=[x for x in A if x['solver']==m and x['scaled']==sc]
                print('A4 scaling',m,sc,'success=',np.mean([int(x['success']) for x in rr]),'iters=',np.median([int(x['iterations']) for x in rr]))
        print('A4 criteria',m,{crit:np.median([float(x['error_deg']) for x in C if x['solver']==m and x['criterion']==crit]) for crit in a4.CRITERIA})
    fail=[x for x in R if x['solver']=='gn' and int(x['angle'])==150 and not int(x['success'])]
    print('A4 GN divergence among failures',np.mean([x['status']=='diverged' for x in fail]))
    for s in [None,.01]:
        v=[a4.shrink_job((s,i))[1] for i in range(100)];print('A4 RERUN damping',s,np.nanmedian(v))

def a5check():
    R=load('A5');E=load('A5','extra.csv')
    def v(mode,frac,start,loss,k='rot_deg'):
        return np.array([float(r[k]) for r in R if r['mode']==mode and float(r['fraction'])==frac and r['start']==start and r['loss']==loss])
    for m in ['scattered','clustered']:
        for f in a5.FRACTIONS:
            for l in ['ls','huber','tukey','ransac']:
                e=v(m,f,'none' if l=='ransac' else 'near',l)
                print('A5',m,f,l,'median,bad=',np.median(e),np.mean(e>5))
    print('A5 clean Huber/LS ratio',np.median(v('scattered',0,'near','huber'))/np.median(v('scattered',0,'near','ls')))
    print('A5 cost ratio',np.median(v('scattered',.2,'near','huber','iterations'))/np.median(v('scattered',.2,'near','ls','iterations')))
    print('A5 clustered30 Tukey DLT',np.median(v('clustered',.3,'dlt','tukey')))
    for mode,f in [('scattered',.2),('clustered',.3),('clustered',.4)]:
        for kind in ['tukey start','huber','tukey','ls']:
            rr=[r for r in E if r['mode']==mode and float(r['fraction'])==f and r['kind']==kind]
            for val in sorted(set(r['value'] for r in rr)):
                e=np.array([float(r['rot_deg']) for r in rr if r['value']==val]);print('A5 extra',mode,f,kind,val,'median,bad,max=',np.median(e),np.mean(e>5),e.max())

def a6check():
    R=load('A6','frames.csv')
    for sub in ['medium','small']:
        for s in a6.SPEEDS:
            for start in a6.STYLE:
                for gap,after in [(0,0),(1,1)]:
                    rr=[r for r in R if r['subset']==sub and int(r['speed'])==s and r['start']==start and int(r['gaps'])==gap and int(r['after_gap'])==after]
                    print('A6',sub,s,start,gap,after,'n,meanit,fail=',len(rr),np.mean([int(r['iterations']) for r in rr]),sum(int(r['failed']) for r in rr))
    for j in [('medium',200,True,7),('small',60,False,2)]:
        got=a6.job(j);rr=[r for r in R if (r['subset'],int(r['speed']),int(r['gaps']),int(r['trial']))==(j[0],j[1],int(j[2]),j[3])]
        mismatch=sum(list(g[:10]) != [r['subset'],int(r['speed']),int(r['gaps']),int(r['trial']),r['start'],int(r['after_gap']),int(r['frame']),int(r['iterations']),int(r['evaluations']),int(r['failed'])] for g,r in zip(got,rr))
        print('A6 RERUN trajectory',j,'rows=',len(got),'mismatch excluding timing=',mismatch)
    with Pool(4) as pool:H=pool.map(a6.hard_job,[(sub,i) for sub in ['medium','small'] for i in range(2000)])
    for sub in ['medium','small']:
        rr=[x for x in H if x[0]==sub];print('A6 RERUN hard',sub,'n=',len(rr),'fail=',sum(x[1] for x in rr),'meanit=',np.mean([x[2] for x in rr]))

def added4():
    # New ablations have only aggregates in the delivered report. Recompute them in full.
    with Pool(4) as pool:
        trn=a4._flat(pool.map(a4.translation_job,[(a,t,i) for a in [15,90,150] for t in [.1,.3,.5] for i in range(300)]))
        rst=a4._flat(pool.map(a4.restart_job,[(a,i) for a in [15,150] for i in range(100)]))
    (ROOT.parent/'a4-added.json').write_text(json.dumps(dict(translation=trn,restart=rst)))
    for a in [15,90,150]:
        for t in [.1,.3,.5]:
            print('A4 RERUN translation',a,t,{m:np.mean([r[4] for r in trn if r[:2]==(a,t) and r[3]==m]) for m in ['gn','lm','pr']})
    for a in [15,150]:
        for m in ['fr','pr']:
            for k in [None,6]:
                rr=[r for r in rst if r[:3]==(a,m,k)];print('A4 RERUN restart',a,m,k,'success,it=',np.mean([r[3] for r in rr]),np.median([r[4] for r in rr]))
    for m in ['gd','fr','pr']:
        print('A4 RERUN line search',m,{c:np.median([r[4] for r in rst if r[:3]==(15,m,f'c2={c}')]) for c in [.1,.4,.9]})

if __name__=='__main__':
    for mode in sys.argv[1:]:globals()[mode]()
