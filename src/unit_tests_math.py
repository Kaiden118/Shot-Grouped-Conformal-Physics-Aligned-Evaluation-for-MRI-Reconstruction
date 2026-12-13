import numpy as np

print("=== 理论机制单元验证 (v2 审稿报告 附录 B.1 a-d) ===")

# (a) C3: 随机留出在组内扰动下会产生跨组泄漏 (哪怕只输出常数的全局均值模型)
rng = np.random.default_rng(42)
n_trials, tau2 = 20000, 1.0
rand_err_mean, rand_err_zero, grp_err_mean, grp_err_zero = [], [], [], []
for _ in range(n_trials):
    b0, b1 = rng.normal(0, np.sqrt(tau2), 2)
    y = np.array([b0]*3 + [b1]*3)
    # 3-vs-3 随机留出
    idx = rng.permutation(6)
    tr, va = y[idx[:3]], y[idx[3:]]
    rand_err_mean.append(np.mean((tr.mean() - va)**2))
    rand_err_zero.append(np.mean((0.0 - va)**2))
    # 3-vs-3 整 shot 留出
    grp_err_mean.append(0.5*(np.mean((y[:3].mean() - y[3:])**2) + np.mean((y[3:].mean() - y[:3])**2)))
    grp_err_zero.append(np.mean(y**2))
print(f"[Test a | C3 泄漏]     随机留出选错(均值{np.mean(rand_err_mean):.3f} < 0真值{np.mean(rand_err_zero):.3f}) | "
      f"整组留出选对(均值{np.mean(grp_err_mean):.3f} > 0真值{np.mean(grp_err_zero):.3f})")

# (b) C1: 独立零均值抖动下，未对齐 L2 偏好高频衰减模糊图 E[e^{-iks}] = e^{-k^2 sigma^2 / 2}
k_grid = np.array([1.0, 2.0, 3.0])
sig = 0.6
shifts = rng.normal(0, sig, size=(50000,))
emp_att = np.abs(np.mean(np.exp(-1j * k_grid[:, None] * shifts[None, :]), axis=1))
th_att = np.exp(-0.5 * (k_grid**2) * (sig**2))
# 全局相位反例 (Codex) & 两姿态L2模糊偏好
a_star = np.array([3.0, 1.0, 1.0], dtype=complex)
a_blur = np.array([3.0, 0.0, 0.0], dtype=complex)
y_p = np.array([3.0, 1j, -1j], dtype=complex)
y_m = np.array([3.0, -1j, 1j], dtype=complex)
unalign_star = np.mean(np.abs(a_star - y_p)**2) + np.mean(np.abs(a_star - y_m)**2)
unalign_blur = np.mean(np.abs(a_blur - y_p)**2) + np.mean(np.abs(a_blur - y_m)**2)
# 平移剖面化对齐 (exp(-i k s) 相位补偿 s = +pi/2 on y_p, -pi/2 on y_m)
ramp_p = np.exp(1j * np.array([0.0, 1.0, -1.0]) * (np.pi/2))
ramp_m = np.exp(-1j * np.array([0.0, 1.0, -1.0]) * (np.pi/2))
align_star = np.mean(np.abs(a_star * ramp_p - y_p)**2) + np.mean(np.abs(a_star * ramp_m - y_m)**2)
align_blur = np.mean(np.abs(a_blur * ramp_p - y_p)**2) + np.mean(np.abs(a_blur * ramp_m - y_m)**2)
print(f"[Test b | C1 高频模糊] k=1..3理论衰减={np.round(th_att,4)} vs 蒙特卡洛={np.round(emp_att,4)}")
print(f"                       未对齐L2错选模糊图(真图{unalign_star:.2f} > 模糊{unalign_blur:.2f}) -> "
      f"运动对齐后选对(真图{align_star:.2f} < 模糊{align_blur:.2f})")

# (c) C10: 满秩但病态多线圈反例 -> 弱编码分歧检测触发拒收
n = np.arange(4)
F = np.fft.fft(np.eye(4), norm="ortho")
S1 = np.diag(np.ones(4))
S2 = np.diag(1.0 + 0.05 * np.exp(2j * np.pi * n / 4.0))
A = np.vstack([F @ S1, F @ S2])
cond_A = np.linalg.cond(A)
# 只采 k=0 和 k=2 两个 shot
idx_obs = [0, 2, 4, 6]
A_sub = A[idx_obs, :]
s_vals = np.linalg.svd(A_sub, compute_uv=False)
_, _, Vh = np.linalg.svd(A_sub)
v_weak = Vh[-1].conj()  # 最弱编码右奇异方向 (A = U diag(s) Vh)
err_near = 0.10 * Vh[0].conj()
err_far = 1.00 * v_weak
obs_r = (np.linalg.norm(A_sub@(err_far-err_near))**2)/(np.linalg.norm(err_far-err_near)**2)
print(f"[Test c | C10 病态界]  欠采样子算子满秩(cond={np.linalg.cond(A_sub):.1f}), 弱奇异值={s_vals[-1]:.4f}: "
      f"远错图(误差1.00)残差={np.linalg.norm(A_sub @ err_far):.4f} < 近错图(误差0.10)残差={np.linalg.norm(A_sub @ err_near):.4f}; "
      f"不可观测分歧占比={1.0-obs_r:.4f} (接近1->触发告警)")

# (d) C11: 自由拟合 theta 吸收错误 vs 候选共用 Shared-theta
x_true = np.cos(np.linspace(0, 2*np.pi, 32))
y_clean = np.fft.fft(x_true, norm="ortho")
x_wrong_shifted = np.roll(x_true, 2)  # 错误位置重建但靠自由拟合theta强行吸走
free_theta_errs = [np.linalg.norm(y_clean * np.exp(-1j*2*np.pi*s*np.fft.fftfreq(32)) - np.fft.fft(x_wrong_shifted, norm="ortho")) for s in np.linspace(-4, 4, 81)]
shared_theta_err = np.linalg.norm(y_clean - np.fft.fft(x_wrong_shifted, norm="ortho"))
print(f"[Test d | C11 参数吸收] 错位图自由调theta残留={min(free_theta_errs):.4f} (把结构错误吞了) vs 共享theta=0锁定残留={shared_theta_err:.4f}")
