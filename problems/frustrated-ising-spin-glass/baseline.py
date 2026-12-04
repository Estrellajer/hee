import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"


def solve(inp):
    """Vectorized MiP-CRIM (AutoSOTA #6308): local-minima-preserving polynomial relaxation + Adam beta1=0.9."""
    j_mat = np.asarray(inp["J"], dtype=np.float64)
    h_vec = np.asarray(inp["h"], dtype=np.float64)
    n = h_vec.shape[0]
    rng = np.random.default_rng(0)

    # Admissible MiP-CRIM parameters: 3*beta*lam^2 < alpha < beta*lam^2 + gamma0
    gamma0 = 0.05
    beta = 0.5
    lam = float(np.sqrt(gamma0 / (2.0 * beta)) * 0.95)
    alpha = 0.5 * (3.0 * beta * lam * lam + beta * lam * lam + gamma0)

    k_outer = 250
    t_inner = 15
    n_traj = 4
    step = 0.5
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    sigma_start = 2e-2
    sigma_end = 1e-4

    a_mat = 2.0 * j_mat - alpha * np.eye(n, dtype=np.float64)
    x_in = rng.normal(0.0, 0.5 * lam, size=(n, n_traj))

    best_raw_e = np.inf
    best_raw_s = None
    best_sync_e = np.inf
    best_sync_s = None

    for outer in range(k_outer):
        x = x_in.copy()
        m = np.zeros((n, n_traj), dtype=np.float64)
        v = np.zeros((n, n_traj), dtype=np.float64)
        for t in range(1, t_inner + 1):
            grad = beta * (x ** 3) + a_mat @ x + (lam * h_vec)[:, None]
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            x = np.clip(x - step * m_hat / (np.sqrt(v_hat) + eps), -lam, lam)

        s_mat = np.where(x >= 0.0, 1.0, -1.0)
        js = j_mat @ s_mat
        energies = (np.sum(s_mat * js, axis=0) + h_vec @ s_mat) / float(n)

        # Check one-flip local-minimum sync condition at vertex y = lam * s
        y_mat = lam * s_mat
        g_y = beta * (y_mat ** 3) + a_mat @ y_mat + (lam * h_vec)[:, None]
        is_sync = np.all(np.sign(g_y) == -s_mat, axis=0)

        idx_min = int(np.argmin(energies))
        if energies[idx_min] < best_raw_e:
            best_raw_e = float(energies[idx_min])
            best_raw_s = s_mat[:, idx_min].copy()

        for tj in range(n_traj):
            if is_sync[tj] and energies[tj] < best_sync_e:
                best_sync_e = float(energies[tj])
                best_sync_s = s_mat[:, tj].copy()

        frac = float(outer + 1) / float(k_outer)
        sigma_k = sigma_start * (sigma_end / sigma_start) ** frac
        x_in = rng.normal(loc=lam * s_mat[:, idx_min : idx_min + 1], scale=np.sqrt(sigma_k), size=(n, n_traj))

    spin_star = best_sync_s if best_sync_s is not None else best_raw_s
    return {"s": np.asarray(spin_star, dtype=np.int64)}
