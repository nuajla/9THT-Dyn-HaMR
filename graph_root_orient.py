import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent


PATH = str(ROOT / "reconstructed_npz/patient_018camP_2_20231207_09_59_17_000300_world_results.npz")

def axisangle_to_rotmat(aa):
    angle = np.linalg.norm(aa)
    if angle < 1e-10: return np.eye(3)
    axis = aa/angle
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)

def geodesic(R1,R2):
    Rrel=R1.T@R2
    tr=np.clip((np.trace(Rrel)-1)/2,-1,1)
    return float(np.degrees(np.arccos(tr)))

data = np.load(PATH, allow_pickle=True)
ro = np.asarray(data['root_orient'])  # (K, N, 3)
ir = np.asarray(data['is_right'])

# Vzemi desno roko
for k in range(ro.shape[0]):
    if ir[k, 0] > 0.5:
        right_idx = k
        break

ro_right = ro[right_idx]  # (N, 3)
N = len(ro_right)

# Geodetska razdalja od FIRST frame
R0 = axisangle_to_rotmat(ro_right[0])
geod_from_start = np.array([geodesic(R0, axisangle_to_rotmat(ro_right[t])) for t in range(N)])

# Geodetska kotna hitrost (frame to frame)
fps = 25.0
omega = np.zeros(N-1)
for t in range(N-1):
    R1 = axisangle_to_rotmat(ro_right[t])
    R2 = axisangle_to_rotmat(ro_right[t+1])
    omega[t] = geodesic(R1, R2) * fps

# Plot
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
t_sec = np.arange(N) / fps

axes[0].plot(t_sec, geod_from_start, lw=0.8)
axes[0].set_ylabel('Geod. razdalja od frame 0 [°]')
axes[0].set_title('Pacient 18: orientacija desne roke')
axes[0].axhline(90, color='orange', ls='--', alpha=0.5)
axes[0].axhline(180, color='red', ls='--', alpha=0.5)
axes[0].grid(alpha=0.3)

axes[1].plot(t_sec[:-1], omega, lw=0.8, color='steelblue')
axes[1].set_ylabel('Kotna hitrost [°/s]')
axes[1].set_xlabel('Čas [s]')
axes[1].axhline(500, color='red', ls='--', alpha=0.5, label='biološka meja ~500°/s')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('patient_018_root_orient.png', dpi=100)
plt.show()
print(f"Min/max geodetska razdalja: {geod_from_start.min():.1f}° / {geod_from_start.max():.1f}°")
print(f"Max kotna hitrost: {omega.max():.1f}°/s")
print(f"Frame z max kotno hitrostjo: frame {np.argmax(omega)} (čas {np.argmax(omega)/fps:.1f}s)")