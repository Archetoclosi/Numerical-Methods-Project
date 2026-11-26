from fractions import Fraction as F
import numpy as np
from nmproj.methods import interp
x=np.linspace(-1,1,64);y=1/(1+25*x*x);q=np.linspace(-1,1,1001);lag=interp.lagrange(x,y,q);new=interp.newton(x,interp.divided_differences(x,y),q);j=np.argmax(abs(lag-new));xx=list(map(F,x));yy=list(map(F,y));z=F(q[j]);p=F(0)
for k in range(len(x)):
 term=yy[k]
 for i in range(len(x)):
  if i!=k:term*=(z-xx[i])/(xx[k]-xx[i])
 p+=term
ref=float(p)
print('64nodes_at',q[j],'rational_oracle',ref,'Lagrange',lag[j],'Newton',new[j])
print('relative_error_Lagrange',abs((lag[j]-ref)/ref),'relative_error_Newton',abs((new[j]-ref)/ref))
