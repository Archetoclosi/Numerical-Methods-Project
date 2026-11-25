from ind import *
# covariance vs simulation, own solver scipy
for yaw,pitch in ((0,0),(20,5),(60,10),(90,0),(90,30)):
  for sig in (0.5,2.0):
    th=np.r_[synthetic.euler_to_rotvec(yaw,pitch,0),0,0,60]; X=M.points('medium')
    rng=np.random.default_rng(3); T=[];A=[];c=[]
    for _ in range(600):
        u=proj(th,X)+sig*rng.standard_normal((len(X),2))
        s=least_squares(res,th,args=(X,u),method='lm',x_scale='jac'); T.append(s.x); A.append(ang(s.x[:3],th[:3]))
        c.append(rel.scores(camera.jacobian(s.x,X,K),s.fun)['covariance'])
    J=camera.jacobian(th,X,K); C=sig**2*np.linalg.inv(J.T@J); E=np.cov(np.array(T).T)
    print(yaw,pitch,sig,'sd ratio emp/pred',np.round(np.sqrt(np.diag(E)/np.diag(C)),2),'RMS angle %.3f  trace-pred %.3f  ratio %.3f'%(np.sqrt(np.mean(np.square(A))),np.median(c),np.sqrt(np.mean(np.square(A)))/np.median(c)))
