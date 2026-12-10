"""실기 UAV 1 의 기록 (node 기록, trim 기록) 을 SITL run 과 같은 방법 (att_loop.welch_tf) 으로 견준다.
usage: python3 -I real_check.py <project root> <real node dir> <trim dir>"""
import os, sys
import numpy as np
ROOT, NODE, TRIM = sys.argv[1:4]
sys.path.insert(0, os.path.join(ROOT, "scripts", "u_flight"))
import att_loop as A

def lag(d, m, I, seg):
    t = d["t"][m]
    out = []
    for ax, name in (("1", "roll"), ("2", "pitch")):
        f, H, c = A.welch_tf(t, d["tb" + ax][m], d["th" + ax][m], seg=seg)
        g, dl, co = [], [], []
        for q in (1.5, 2.0, 2.5, 3.0, 4.0):
            i = int(np.argmin(np.abs(f - q)))
            r = H[i] * I[int(ax) - 1] * (2j * np.pi * f[i]) ** 2
            g.append(abs(r)); dl.append(-np.angle(r) / (2 * np.pi * f[i]) * 1e3); co.append(float(c[i]))
        w = np.array(co)                                      # coherence 가중 평균
        out.append(f"{name}: gain {np.average(g, weights=w):.2f} ({min(g):.2f}-{max(g):.2f}), lag {np.average(dl, weights=w):.0f} ms ({min(dl):.0f}-{max(dl):.0f}), coh {min(co):.2f}-{max(co):.2f}")
    return "; ".join(out)

print("== torque -> attitude, as the controller sees it (node record), segments of 4 s")
I_real = [0.0169, 0.020]                                      # config/vehicle_real_q250.yaml inertia (공칭값, 실측 아님) [kg m^2]
for name in ("f1_log409", "f2_log410", "f3_log411", "f4_log416"):
    d = A.load_log(os.path.join(NODE, name, "flight.csv"))
    m = (d["tqon"] > 0.5) & np.isfinite(d["tb1"])
    t = d["t"][m]
    atk = float(np.nanmax(np.abs(np.c_[d["atk_x"], d["atk_y"], d["atk_z"]])))
    print(f"{name}: ours {t[-1] - t[0]:.1f} s ({m.sum()} rows), attack max {atk:g}, atk_on rows {int(np.nansum(d['atk_on'] > 0.5))}, t_traj max {np.nanmax(d['t_traj']):.2f}, "
          f"tick_ms p50 {np.nanmedian(d['tick_ms'][m]):.1f}, age_att p50 / p95 {1e3 * np.nanmedian(d['age_att'][m]):.1f} / {1e3 * np.nanpercentile(d['age_att'][m], 95):.1f} ms, "
          f"age_rate {1e3 * np.nanmedian(d['age_rate'][m]):.1f} / {1e3 * np.nanpercentile(d['age_rate'][m], 95):.1f} ms")
    if t[-1] - t[0] >= 7.5:
        print("   ", lag(d, m, I_real, 4.0))
U = os.path.join(ROOT, "results", "u_flight")
import yaml
I_sim = yaml.safe_load(open(os.path.join(ROOT, "config", "vehicle_isaac45_local.yaml"), encoding="utf-8"))["inertia"]["value"]
# 견줄 SITL hover run: O0 세 개 (link buffer 21.3 ms = loop 지연 64 ms 또는 8.3 ms, sine 꼴 trim 흔들림 5 / 7) 와 M4 하나
for run in ("C-T1_mpc_smc_hover_O0_d21.3j1.5_n075_trim5", "C-T1_mpc_smc_hover_O0_d21.3j1.5_n075_trim7", "C-T1_mpc_smc_hover_O0_d8.3j1.5_n075_trim5",
            "C-T2h_mpc_smc_hover_M4_d21.3j1.5_n075_trim5"):
    p = os.path.join(U, run, "uav1", "flight.csv")
    if not os.path.exists(p):
        print(run, "missing"); continue
    d = A.load_log(p)
    m = (d["tqon"] > 0.5) & np.isfinite(d["tb1"])
    t = d["t"][m]
    print(f"SITL {run}: ours {t[-1] - t[0]:.1f} s")
    print("    all:      ", lag(d, m, I_sim, 4.0))
    k = np.where(m)[0]; k = k[d["t"][k] - t[0] <= 11.7]   # 실기 O0 비행이 멈추기 전까지의 가장 긴 구간과 같은 길이
    mm = np.zeros(len(m), bool); mm[k] = True
    print("    first 11.7 s:", lag(d, mm, I_sim, 4.0))

print("== trim record (wiring A = PX4 flies the attitude), 50 Hz")
import csv
for fn in sorted(os.listdir(TRIM)):
    if not fn.endswith(".csv"):
        continue
    rows = [r for r in csv.reader(open(os.path.join(TRIM, fn), encoding="utf-8")) if r and not r[0].startswith("#")]
    a = np.array(rows, float)
    t, ours, R, P = a[:, 0], a[:, 2], a[:, 4], a[:, 6]
    px4 = ours < 0.5
    # PX4 가 attitude 를 날린 구간들 (0.1 s 넘게 끊기거나 제어기가 바뀌면 새 구간)
    dt = np.diff(t)
    brk = np.where((dt > 0.1) | (np.diff(px4.astype(int)) != 0))[0]
    edges = np.r_[0, brk + 1, len(t)]
    segs = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if px4[edges[i]]]
    tot = sum(t[b - 1] - t[a_] for a_, b in segs)
    line = f"{fn}: PX4 stretches {len(segs)}, total {tot:.0f} s, longest {max(t[b - 1] - t[a_] for a_, b in segs):.0f} s"
    ch = {"r": [], "p": []}
    for a_, b in segs:
        n4 = int(round(4.0 / 0.02))
        if b - a_ > n4 + 10:
            ch["r"].append(np.abs(R[a_ + n4:b] - R[a_:b - n4])); ch["p"].append(np.abs(P[a_ + n4:b] - P[a_:b - n4]))
    if ch["r"]:
        cr, cp = np.concatenate(ch["r"]), np.concatenate(ch["p"])
        line += (f" | mean roll {R[px4].mean():+.1f} pitch {P[px4].mean():+.1f}, std {R[px4].std():.1f} / {P[px4].std():.1f} rad/s^2 | change within 4 s: "
                 f"median {np.median(cr):.1f} / {np.median(cp):.1f}, p90 {np.percentile(cr, 90):.1f} / {np.percentile(cp, 90):.1f}, max {cr.max():.1f} / {cp.max():.1f}")
    print(line)
print("sine of peak-to-peak D, period 8 s: change within 4 s median 0.71 D, p90 0.99 D, max D; std 0.35 D")
