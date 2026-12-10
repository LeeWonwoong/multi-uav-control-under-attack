"""다중 기체 containment 의 그래프 행렬과 이웃 평균 기준.

UAV i 는 이웃 UAV j (a_ij > 0) 와 leader k (g_ik > 0) 의 가중 평균을 기준으로 따라간다. 정상 상태에서 UAV 들은
leader 들의 convex 결합 W x_lead 에 선다.
"""
from __future__ import annotations
import numpy as np 
from common.types import Ref

def graph_matrices(adjacency, pinning) -> dict:
    """adjacency A (N, N), pinning G (N, F) 에서 containment 행렬을 만든다.

    c_i = sum_j a_ij + sum_k g_ik,  LG = diag(c) - A (= L + diag(G 1)),
    W = LG^-1 G (정상 상태 x = W x_lead, 행 합 1),  Hn = diag(c)^-1 LG = I - diag(c)^-1 A."""

    A = np.asarray(adjacency, dtype = float)  # a_ij > 0: UAV i 가 UAV j 를 듣는다
    G = np.asarray(pinning, dtype = float)  # g_ik > 0: UAV i 가 leader k 를 듣는다
    N = A.shape[0]\

    if A.shape != (N, N) or G.ndim != 2 or G.shape[0] != N:
        raise ValueError(f"adjacency must be (N, N) and pinning (N, F), got {A.shape} and {G.shape}")
    if np.any(np.diag(A) != 0.0):
        raise ValueError("adjacency: a_ii must be 0 (a UAV does not listen to itself)")

    c = A.sum(axis=1) + G.sum(axis=1)  # 이웃 평균의 분모

    if np.any(c <= 0.0):
        raise ValueError(f"UAV {int(np.argmin(c)) + 1} hears nobody (c_i = 0)")
    LG = np.diag(c) - A     

    if np.linalg.matrix_rank(LG) < N :  # 어느 leader 에서도 닿지 않는 UAV 가 있으면 특이
        raise ValueError ("L + G is singular : some UAV is not reached from any leader")

    W = np.linalg.solve(LG,G) 
    Hn = np.linalg.solve(np.diag(c),LG)

    return {"A": A, "G": G, "c": c, "LG": LG, "W": W, "Hn": Hn}


class ContainmentReference:
    """UAV i 의 기준 = (1/c_i) (sum_j a_ij x_j + sum_k g_ik x_k^L). p, v, a 에 같은 식을 쓴다."""

    def __init__(self, adjacency, pinning):
        m = graph_matrices(adjacency, pinning)
        self.A, self.G, self.c = m["A"], m["G"], m["c"]
        self.LG, self.W, self.Hn = m["LG"], m["W"], m["Hn"]
        self.N, self.F = self.G.shape

    def average(self, i, x_uav, x_lead):
        # x_uav (N, 3), x_lead (F, 3)
        avg = (self.A[i] @ np.asarray(x_uav, dtype = float) + self.G[i] @ np.asarray(x_lead, dtype = float)) / self.c[i]
        return avg
    
    def ref (self,i, t, p, v, a, lp, lv, la, yaw = 0.0) -> Ref :
        return Ref(t=t, p=self.average(i,p,lp), v=self.average(i,v,lv), a=self.average(i,a,la), yaw=yaw)
    
    def error (self,i,p,v,lp,lv) :
        """국소 containment 오차 c_i (x_i - 평균) = sum_j a_ij (x_i - x_j) + sum_k g_ik (x_i - x_k^L), [e_p; e_v] (6,)."""
        e_p = np.asarray(p,float)[i] - self.average(i,p,lp)
        e_v = np.asarray(v,float)[i] - self.average(i,v,lv)
        return self.c[i] * np.concatenate([e_p,e_v])

    def steady_state (self,x_lead):
        """정상 상태 자리 W x_lead (N, 3)."""
        return self.W @ np.asarray(x_lead, dtype = float)
        
def network_model(Hn, K1, dt, command_ff=False):
    """한 축에서 N 대를 묶은 이산 폐루프 (Acl, Bw, C). 단일 기체 gain K1 을 모두에 쓸 때의 안정성과 공격 전파를 본다.

    eps_{k+1} = Acl eps_k + Bw w_k,  z = C eps = [eps; u_fb],  eps = 기체별 [e_p; e_v] 를 쌓은 것."""
    Hn = np.asarray(Hn, dtype=float)
    K1 = np.asarray(K1, dtype=float).reshape(1, 2)     # 한 축의 [k_p, k_v]
    N = Hn.shape[0]
    h = float(dt)
    A1 = np.array([[1.0, h], [0.0, 1.0]])               # 한 축의 이중 적분기, ZOH
    B1 = np.array([[h * h / 2.0], [h]])
    I = np.eye(N)

    if command_ff:                                     # 이웃의 명령까지 feed-forward 하면 이웃의 feedback 이 지워진다
        Acl = np.kron(I, A1-B1@K1)
    else:                                              # 기본: 이웃의 feedback 이 자기 오차에 남는다
        Acl = np.kron(I, A1) - np.kron(Hn,B1@K1)

    Bw = np.kron(Hn, B1)                               # d_i = w_i - (1/c_i) sum_j a_ij w_j
    C = np.vstack([np.eye(2 * N), -np.kron(I, K1)])    # z = [eps; u_fb]
    return Acl, Bw, C

def trust_weights(adjacency, pinning, beta):
    """이웃 가중치 beta in [0, 1] 를 적용한 (A_b, G_b).

    a_ij 중 (1 - beta) 몫을 이웃 j 의 정상 상태 자리 (W x_lead)_j 로 돌린다: A_b = beta A, G_b = G + (1 - beta) A W.
    c_i 와 정상 상태 W 는 그대로다. beta = 1 이면 원래 그래프, beta = 0 이면 leader 정보만 쓴다.
    beta 를 낮추면 공격이 이웃으로 번지는 양이 줄고, 순환 그래프 때문에 줄어든 안정 여유가 돌아온다."""
    b = float(beta)

    if not 0.0 <= b <= 1.0 :
        raise ValueError(f"beta must be in [0, 1], got {beta!r}")
    m = graph_matrices(adjacency, pinning)       # 원래 그래프의 A, G, W

    A_b = b * m["A"]
    G_b = m["G"] + (1-b) * m["A"] @ m["W"]
    return A_b, G_b