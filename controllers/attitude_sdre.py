"""자세 SDRE: 매 tick 현재 Theta, Theta_dot 에서 상태 의존 모델을 만들어 ZOH 이산화하고 DARE 를 다시 푼다.

Q, R 은 자세 LQR(sdre) 또는 LQI(sdre_lqi) 블록과 같다. 호버에서는 LQR · LQI 와 같은 gain 이 된다.
"""
from __future__ import annotations

import numpy as np

from common.frames import compute_C_exact, compute_J

from .attitude_feedback import AttitudeFeedback
from .design import lqr
from .models import c2d_zoh

class AttitudeSDRE(AttitudeFeedback):
    name = "sdre"
    gains_key = "lqr"
    
    def __init__ (self,cfg,veh,dt):
      super().__init__(cfg,veh,dt)
      c= cfg[self.gains_key]
      q = (list(c["Qi_diag"]) if self.integral else []) + list(c["Q_diag"])
      self.Q , self.R = np.diag(q), np.diag(c["R_diag"])
      self.K_hover = self.K.copy()
      self.n_fail = 0
   
    def model (self,att):
      """Theta_ddot = J(Theta)^-1 (u_r - C(Theta, Theta_dot) Theta_dot) 의 (A(x), B(x)), 연속시간."""
      Ji = np.linalg.inv(compute_J(att.euler,self.I))
      C = compute_C_exact(att.euler,att.euler_dot,self.I)
      Z = np.zeros((3,3))
      I3 = np.eye(3)
      
      if self.integral:
        A = np.block([[Z,I3,Z],[Z,Z,I3], [Z, Z, - Ji @ C]])
        B = np.vstack([Z,Z,Ji])
      else:
        A = np.block([[Z,I3], [Z,-Ji @ C]])
        B = np.vstack([Z,Ji])
      return A,B 
    
    def compute(self, att, ref, dt):
      A, B = self.model(att)
      Ad, Bd = c2d_zoh(A,B,self.dt)
      
      try :
        self.K = lqr(Ad,Bd,self.Q,self.R,True).K
      except (np.linalg.LinAlgError, ValueError):    # 풀리지 않으면 이 tick 은 호버 gain 을 쓴다
            self.K, self.n_fail = self.K_hover, self.n_fail + 1
            
      return super().compute(att,ref,dt)

class AttitudeSDRELQI(AttitudeSDRE):
    name = "sdre_lqi"
    gains_key = "lqi"
