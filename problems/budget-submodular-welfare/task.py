import math
import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"
MODE = "maximize"
TARGET = 0.72
CASES = 6
TIME_LIMIT_S = 15.0

N_ITEMS = 240
DIM = 48
K_RANK = 6
N_GROUPS = 8
BUDGET = 100.0
ALPHA = 3.0


def generate(seed: int):
    rng = np.random.default_rng(seed)
    q_orth, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))

    # U has shape (N_ITEMS, DIM, K_RANK); A(S) = I_d + sum_{i in S} U[i] @ U[i].T
    U = np.zeros((N_ITEMS, DIM, K_RANK), dtype=np.float64)
    costs = np.zeros(N_ITEMS, dtype=np.float64)
    groups = np.zeros(N_ITEMS, dtype=np.int64)
    r = np.zeros(N_ITEMS, dtype=np.float64)

    # 1. Complementary orthogonal-subspace anchors (4 items): cost ~24.0..24.9 so all 4 fit in B=100.
    for idx in range(4):
        sub = q_orth[:, idx * 6:(idx + 1) * 6]
        rot, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        gains = rng.uniform(6.0, 7.2, size=6)
        U[idx] = sub @ (rot * gains[None, :])
        costs[idx] = float(rng.uniform(24.0, 24.9))
        groups[idx] = idx
        r[idx] = float(rng.uniform(3.0, 4.5))

    # 2. High-cost marginal traps (22 items): high singleton logdet across anchor subspaces, low density.
    for idx in range(4, 26):
        cols = rng.choice(24, size=K_RANK, replace=False)
        sub = q_orth[:, cols]
        rot, _ = np.linalg.qr(rng.normal(size=(K_RANK, K_RANK)))
        gains = rng.uniform(9.0, 11.0, size=K_RANK)
        U[idx] = sub @ (rot * gains[None, :])
        costs[idx] = float(rng.uniform(60.0, 78.0))
        groups[idx] = idx % N_GROUPS
        r[idx] = float(rng.uniform(1.5, 2.5))

    # 3. High-density cannibal decoys (24 items, 6 per anchor subspace): overlap anchor directions,
    #    steep initial density that spoils anchor marginal gain when chosen early.
    for idx in range(26, 50):
        c_idx = (idx - 26) // 6
        sub = q_orth[:, c_idx * 6:(c_idx + 1) * 6]
        rot, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        gains = np.array([
            rng.uniform(2.4, 2.8),
            rng.uniform(2.4, 2.8),
            rng.uniform(1.3, 1.7),
            rng.uniform(1.3, 1.7),
            rng.uniform(0.2, 0.4),
            rng.uniform(0.2, 0.4),
        ])
        U[idx] = sub @ (rot * gains[None, :])
        costs[idx] = float(rng.uniform(5.0, 5.7))
        groups[idx] = 4 + (idx % 4)
        r[idx] = float(rng.uniform(0.4, 0.7))

    # 4. Secondary trap items (72 items, 6 per secondary 2D subspace in dims 24..47).
    for idx in range(50, 122):
        d_c = (idx - 50) % 12
        sec_cols = np.arange(24 + 2 * d_c, 24 + 2 * d_c + 2)
        other_pool = np.concatenate([np.arange(24, 24 + 2 * d_c), np.arange(24 + 2 * d_c + 2, DIM)])
        cols = np.concatenate([sec_cols, rng.choice(other_pool, size=4, replace=False)])
        sub = q_orth[:, cols]
        rot, _ = np.linalg.qr(rng.normal(size=(K_RANK, K_RANK)))
        gains = np.array([
            rng.uniform(1.6, 2.0),
            rng.uniform(1.6, 2.0),
            rng.uniform(0.3, 0.5),
            rng.uniform(0.3, 0.5),
            rng.uniform(0.15, 0.3),
            rng.uniform(0.15, 0.3),
        ])
        U[idx] = sub @ (rot * gains[None, :])
        costs[idx] = float(rng.uniform(4.8, 5.6))
        groups[idx] = idx % N_GROUPS
        r[idx] = float(rng.uniform(0.7, 1.1))

    # 5. Background items (118 items): mixed overlap on dims 24..47.
    for idx in range(122, N_ITEMS):
        cols = rng.choice(np.arange(24, DIM), size=K_RANK, replace=False)
        sub = q_orth[:, cols]
        rot, _ = np.linalg.qr(rng.normal(size=(K_RANK, K_RANK)))
        gains = rng.uniform(0.4, 0.85, size=K_RANK)
        U[idx] = sub @ (rot * gains[None, :])
        costs[idx] = float(rng.uniform(5.0, 18.0))
        groups[idx] = idx % N_GROUPS
        r[idx] = float(rng.uniform(0.2, 0.8))

    perm = rng.permutation(N_ITEMS)
    return {
        "U": U[perm],
        "costs": costs[perm],
        "groups": groups[perm],
        "r": r[perm],
        "budget": float(BUDGET),
        "alpha": float(ALPHA),
        "n_groups": int(N_GROUPS),
    }


def _extract_selected(out, n_items: int):
    if not isinstance(out, dict) or "selected" not in out:
        return None
    sel = out["selected"]
    if isinstance(sel, np.ndarray):
        if sel.ndim != 1 or not np.issubdtype(sel.dtype, np.integer) or np.issubdtype(sel.dtype, np.bool_):
            return None
        idxs = [int(v) for v in sel.tolist()]
    elif isinstance(sel, (list, tuple)):
        idxs = []
        for v in sel:
            if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)):
                return None
            idxs.append(int(v))
    else:
        return None
    if any(i < 0 or i >= n_items for i in idxs):
        return None
    if len(set(idxs)) != len(idxs):
        return None
    return idxs


def verify(inp, out, ref_out) -> bool:
    costs = inp["costs"]
    n_items = int(len(costs))
    idxs = _extract_selected(out, n_items)
    if idxs is None:
        return False
    total_cost = sum(float(costs[i]) for i in idxs)
    return bool(math.isfinite(total_cost) and total_cost <= float(inp["budget"]) + 1e-9)


def score(inp, out) -> float:
    U = np.asarray(inp["U"], dtype=np.float64)
    costs = np.asarray(inp["costs"], dtype=np.float64)
    groups = np.asarray(inp["groups"], dtype=np.int64)
    r = np.asarray(inp["r"], dtype=np.float64)
    budget = float(inp["budget"])
    alpha = float(inp["alpha"])
    n_groups = int(inp["n_groups"])
    n_items, dim, k_rank = U.shape

    idxs = _extract_selected(out, n_items)
    if idxs is None:
        return 0.0

    if len(idxs) == 0:
        welfare = 0.0
    else:
        u_sel = U[idxs]
        mat = np.eye(dim, dtype=np.float64) + np.einsum("ndk,nek->de", u_sel, u_sel)
        _, ld = np.linalg.slogdet(mat)
        grp_sum = np.bincount(groups[idxs], weights=r[idxs], minlength=n_groups)
        welfare = float(ld) + float(alpha * np.sum(np.log1p(grp_sum)))

    # Normalize by singleton fractional-knapsack upper bound (guaranteed >= OPT by Hadamard/Fischer + log1p subadditivity).
    gram_s = np.eye(k_rank, dtype=np.float64)[None, :, :] + np.einsum("ndk,ndl->nkl", U, U)
    _, sing_ld = np.linalg.slogdet(gram_s)
    sing = sing_ld + alpha * np.log1p(r)
    order = np.argsort(-(sing / costs))
    rem = budget
    fk_ub = 0.0
    for i in order:
        ci = float(costs[i])
        if ci <= rem:
            fk_ub += float(sing[i])
            rem -= ci
        else:
            fk_ub += float(sing[i]) * (rem / ci)
            break
    if fk_ub <= 0.0:
        return 0.0
    return float(welfare / fk_ub)
