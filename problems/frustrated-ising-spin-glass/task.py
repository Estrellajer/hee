import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"
MODE = "minimize"
TARGET = -3.325
CASES = 6
TIME_LIMIT_S = 15.0

N_SPINS = 512


def generate(seed: int):
    rng = np.random.default_rng(seed)
    n = N_SPINS
    perm = rng.permutation(n)
    tau = rng.choice([-1.0, 1.0], size=n)

    # Mixed-size frustrated signed community domains (32 x 10 + 16 x 12 = 512)
    sizes = [10] * 32 + [12] * 16
    rng.shuffle(sizes)
    blocks = []
    pos = 0
    for sz in sizes:
        blocks.append(perm[pos : pos + sz])
        pos += sz
    n_blocks = len(blocks)

    j_blk = np.zeros((n, n), dtype=np.float64)
    for idx in blocks:
        sz = len(idx)
        w = rng.uniform(4.4, 5.6) * (10.0 / sz) ** 0.5
        for ii in range(sz):
            for jj in range(ii + 1, sz):
                u, v = idx[ii], idx[jj]
                j_blk[u, v] = j_blk[v, u] = -w * tau[u] * tau[v]
        for _ in range(2):
            ii, jj = rng.choice(sz, size=2, replace=False)
            u, v = idx[ii], idx[jj]
            j_blk[u, v] = -j_blk[u, v]
            j_blk[v, u] = -j_blk[v, u]

    # Inter-domain frustrated SK + frustrated triads
    w_blk = rng.standard_normal((n_blocks, n_blocks))
    w_blk = (w_blk + w_blk.T) / np.sqrt(2.0 * n_blocks)
    for _ in range(6 * n_blocks):
        a, b, c = rng.choice(n_blocks, size=3, replace=False)
        s1, s2, s3 = rng.choice([-1.0, 1.0], size=3)
        if s1 * s2 * s3 < 0:
            s3 = -s3
        w = rng.uniform(0.22, 0.42)
        for u, v, sg in ((a, b, s1), (b, c, s2), (a, c, s3)):
            w_blk[u, v] += w * sg
            w_blk[v, u] += w * sg
    np.fill_diagonal(w_blk, 0.0)

    j_inter = np.zeros((n, n), dtype=np.float64)
    noise_mask = rng.uniform(0.7, 1.3, size=(n, n))
    noise_mask = 0.5 * (noise_mask + noise_mask.T)
    for b1 in range(n_blocks):
        i1 = blocks[b1]
        for b2 in range(b1 + 1, n_blocks):
            i2 = blocks[b2]
            denom = np.sqrt(len(i1) * len(i2))
            val = w_blk[b1, b2] / denom
            sub = val * np.outer(tau[i1], tau[i2]) * noise_mask[np.ix_(i1, i2)]
            j_inter[np.ix_(i1, i2)] = sub
            j_inter[np.ix_(i2, i1)] = sub.T

    # Multi-scale spin-level Sherrington-Kirkpatrick background
    w1 = rng.standard_normal((n, n))
    w1 = (w1 + w1.T) / np.sqrt(2.0 * n)
    w2 = rng.standard_normal((n, n)) * (rng.random((n, n)) < 0.12)
    w2 = (w2 + w2.T) / np.sqrt(2.0 * 0.12 * n)

    j_mat = j_blk + 2.2 * j_inter + 0.5 * w1 + 0.4 * w2
    j_mat = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_mat, 0.0)

    # Non-zero symmetry-breaking external field h
    h_macro = np.zeros(n, dtype=np.float64)
    for b in range(n_blocks):
        h_macro[blocks[b]] = rng.standard_normal() * 1.1 * tau[blocks[b]]
    h_raw = rng.standard_normal(n) * 0.8 + h_macro

    scale = np.sqrt(np.mean(j_mat ** 2) * n) + 1e-12
    j_norm = np.ascontiguousarray(j_mat / scale, dtype=np.float64)
    h_norm = np.ascontiguousarray(h_raw / (0.35 * scale), dtype=np.float64)
    return {"J": j_norm, "h": h_norm}


def verify(inp, out, ref_out) -> bool:
    if not isinstance(out, dict) or "s" not in out:
        return False
    s = out["s"]
    if isinstance(s, np.ndarray):
        if s.ndim != 1 or s.shape[0] != N_SPINS:
            return False
        if s.dtype.kind not in ("i", "u", "f"):
            return False
        arr = np.asarray(s, dtype=np.float64)
    elif isinstance(s, (list, tuple)):
        if len(s) != N_SPINS:
            return False
        for v in s:
            if not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, (bool, np.bool_)):
                return False
        arr = np.asarray(s, dtype=np.float64)
    else:
        return False

    if not bool(np.all(np.isfinite(arr))):
        return False
    return bool(np.all((arr == 1.0) | (arr == -1.0)))


def score(inp, out) -> float:
    j_mat = np.asarray(inp["J"], dtype=np.float64)
    h_vec = np.asarray(inp["h"], dtype=np.float64)
    s = np.asarray(out["s"], dtype=np.float64)
    return float((s @ j_mat @ s + h_vec @ s) / N_SPINS)
