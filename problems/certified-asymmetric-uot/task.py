import numpy as np
from scipy.special import logsumexp

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
MODE = "speedup"
TARGET = 10.0
CASES = 5
ROUNDS = 7
TIME_LIMIT_S = 20.0

ABS_TOL = 1e-12
REL_TOL = 1e-11


def generate(seed):
    rng = np.random.default_rng(seed)
    n, m, dims, clusters = 128, 144, 4, 8
    a_ids = np.arange(n) % clusters
    b_ids = np.arange(m) % clusters
    rng.shuffle(a_ids)
    rng.shuffle(b_ids)
    centers = rng.normal(0.0, 0.73, (clusters, dims))
    x = centers[a_ids] + rng.normal(0.0, 0.16, (n, dims))
    y = centers[b_ids] + rng.normal(0.0, 0.19, (m, dims))
    penalty = rng.uniform(0.01, 0.18, (n, m))
    c = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2) + penalty
    a = rng.lognormal(0.0, 0.8, n) * rng.lognormal(0.0, 0.9, clusters)[a_ids]
    b = rng.lognormal(0.0, 0.8, m) * rng.lognormal(0.0, 0.9, clusters)[b_ids]
    a /= a.sum()
    b *= rng.uniform(0.63, 1.37) / b.sum()
    return {"C": c, "a": a, "b": b, "eps": rng.uniform(0.0117, 0.02115),
            "rho_a": rng.uniform(3.75, 8.0), "rho_b": rng.uniform(7.2, 12.0)}


def kl_from_logs(logp, logq):
    z = logp - logq
    # Stable near equality, with the regular p*(log p-log q)-p+q form otherwise.
    p, q = np.exp(logp), np.exp(logq)
    near = np.abs(z) < 0.1
    zn = np.clip(z, -0.1, 0.1)
    small = q * (np.exp(zn) * zn - np.expm1(zn))
    regular = p * z - p + q
    return float(np.sum(np.maximum(0.0, np.where(near, small, regular))))


def certificate(inp, out):
    a, b, c = inp["a"], inp["b"], inp["C"]
    ea, eb, eps = inp["rho_a"], inp["rho_b"], inp["eps"]
    f, g = out["f"], out["g"]
    logp = (f[:, None] + g[None, :] - c) / eps
    logra = logsumexp(logp, axis=1)
    logrbb = logsumexp(logp, axis=0)
    logqa, logqb = np.log(a) - f / ea, np.log(b) - g / eb
    return ea * kl_from_logs(logra, logqa) + eb * kl_from_logs(logrbb, logqb)


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out) != {"f", "g"}:
        return False
    for name, key in (("f", "a"), ("g", "b")):
        v = out[name]
        if not isinstance(v, np.ndarray) or v.dtype != np.float64 or v.shape != inp[key].shape:
            return False
        if not bool(np.all(np.isfinite(v))) or np.max(np.abs(v)) > 32.0:
            return False
    logpmax = np.max((out["f"][:, None] + out["g"][None, :] - inp["C"]) / inp["eps"])
    if logpmax > 80:
        return False
    gap = certificate(inp, out)
    scale = inp["rho_a"] * inp["a"].sum() + inp["rho_b"] * inp["b"].sum()
    return bool(np.isfinite(gap) and 0 <= gap <= ABS_TOL + REL_TOL * scale)
