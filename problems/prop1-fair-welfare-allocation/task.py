import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"
MODE = "maximize"
TARGET = 0.940
CASES = 6
TIME_LIMIT_S = 15.0

N_AGENTS = 32
M_GOODS = 384
EPS = 1e-12
PROP1_TOL = 1e-9


def generate(seed: int):
    rng = np.random.default_rng(int(seed))
    n = N_AGENTS
    m = M_GOODS
    val = np.zeros((n, m), dtype=np.float64)
    n_dom, n_mid, n_spc, groups = 6, 10, 16, 4

    # Block 1: Scarce high-value group-specific bridge goods (high efficiency for Tier M and own Tier S subgroup).
    m1 = int(0.15 * m)
    for idx in range(m1):
        grp = idx % groups
        q = rng.uniform(0.85, 0.98)
        val[:n_dom, idx] = q * rng.uniform(0.94, 1.0, size=n_dom)
        val[n_dom:n_dom + n_mid, idx] = q * rng.uniform(0.85, 0.91, size=n_mid)
        val[n_dom + n_mid:, idx] = q * rng.uniform(0.25, 0.35, size=n_spc)
        s_lo = n_dom + n_mid + grp * (n_spc // groups)
        s_hi = n_dom + n_mid + (grp + 1) * (n_spc // groups)
        val[s_lo:s_hi, idx] = q * rng.uniform(0.79, 0.87, size=s_hi - s_lo)

    # Block 2: Small-scale bridge goods (cheap fallback for Tier M, poor small-item fallback for Tier S).
    m2 = int(0.50 * m)
    q2 = rng.uniform(0.22, 0.36, size=(1, m2))
    val[:n_dom, m1:m1 + m2] = q2 * rng.uniform(0.92, 1.0, size=(n_dom, m2))
    val[n_dom:n_dom + n_mid, m1:m1 + m2] = q2 * rng.uniform(0.74, 0.82, size=(n_mid, m2))
    val[n_dom + n_mid:, m1:m1 + m2] = q2 * rng.uniform(0.30, 0.42, size=(n_spc, m2))

    # Block 3: Large contested goods driving heterogeneous proportionality targets.
    for g in range(m1 + m2, m - 3):
        q3 = rng.uniform(0.85, 0.99)
        val[:n_dom, g] = q3 * rng.uniform(0.94, 1.0, size=n_dom)
        val[n_dom:n_dom + n_mid, g] = q3 * rng.uniform(0.70, 0.78, size=n_mid)
        val[n_dom + n_mid:, g] = q3 * rng.uniform(0.25, 0.36, size=n_spc)

    # Three universally top-valued anchor goods set MIV = 1.0 cleanly for every agent.
    val[:, m - 3:] = 1.0

    val = val[rng.permutation(n)][:, rng.permutation(m)]
    maxima = val.max(axis=1, keepdims=True)
    pos = maxima[:, 0] > EPS
    val[pos] = val[pos] / maxima[pos]
    return {"V": val}


def verify(inp, out, ref_out) -> bool:
    if not isinstance(out, dict) or set(out) != {"alloc"}:
        return False
    val = np.asarray(inp["V"], dtype=np.float64)
    n, m = val.shape
    alloc = out["alloc"]

    if isinstance(alloc, np.ndarray):
        if alloc.ndim != 1 or alloc.shape != (m,):
            return False
        if not np.issubdtype(alloc.dtype, np.integer):
            return False
        arr = np.asarray(alloc, dtype=np.int64)
    elif isinstance(alloc, (list, tuple)):
        if len(alloc) != m:
            return False
        for item in alloc:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                return False
        arr = np.asarray(alloc, dtype=np.int64)
    else:
        return False

    if int(arr.min()) < 0 or int(arr.max()) >= n:
        return False

    targets = val.sum(axis=1) / float(n)
    for i in range(n):
        total = float(val[i].sum())
        if total <= EPS:
            continue
        own_mask = arr == i
        own_val = float(val[i, own_mask].sum())
        best_out = 0.0 if bool(np.all(own_mask)) else float(val[i, ~own_mask].max())
        if own_val + best_out < float(targets[i]) - PROP1_TOL:
            return False
    return True


def score(inp, out) -> float:
    val = np.asarray(inp["V"], dtype=np.float64)
    arr = np.asarray(out["alloc"], dtype=np.int64)
    welfare = float(val[arr, np.arange(val.shape[1])].sum())
    welfare_opt = float(val.max(axis=0).sum())
    return 1.0 if welfare_opt <= EPS else welfare / welfare_opt
