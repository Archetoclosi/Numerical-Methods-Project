from audit_independent import gaps
for k,kw in [('correlated_noise',{'noise_rho':.8}),('fast_session',{'dt_scale':.047/.064}),('slow_session',{'dt_scale':.097/.064})]:
 print(k,gaps(trials=200,sigma=.4,durations=(.2,.4,1,2),**kw),flush=True)
