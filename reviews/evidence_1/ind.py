# independent implementations (nmproj used only to generate data / to be compared)
import sys; sys.path.insert(0,'../copy')
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from scipy.optimize import least_squares, minimize
from nmproj.problems import camera, face_model, synthetic
from nmproj.methods import solvers, robust, reliability as rel, dlt, lsq
from nmproj.problems.metrics import rotation_error_deg as red
M,K=face_model.load(),camera.default_intrinsics()
def proj(th,X): 
    P=Ro.from_rotvec(th[:3]).apply(X)+th[3:]; q=P@K.T; return q[:,:2]/q[:,2:]
def res(th,X,u): return (u-proj(th,X)).ravel()
def ang(a,b): return np.degrees((Ro.from_rotvec(a)*Ro.from_rotvec(b).inv()).magnitude())
