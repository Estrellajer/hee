import numpy as np
from scipy.special import logsumexp

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
OMEGA = 1.7


def logmv(kernel, neg_c, u):
    mx = np.max(u)
    val = kernel @ np.exp(u - mx)
    if np.min(val) < 1e-250:
        return logsumexp(neg_c + u[None, :], axis=1)
    return np.log(val) + mx


def solve(inp):
    c, a, b = inp["C"], inp["a"], inp["b"]
    ra, rb, eps = inp["rho_a"], inp["rho_b"], inp["eps"]
    la, lb = np.log(a), np.log(b)
    f, g = np.zeros_like(a), np.zeros_like(b)
    ln_kernel = -c/eps
    kernel = np.exp(ln_kernel)
    om = OMEGA
    best = np.inf
    goodf, goodg = f.copy(), g.copy()
    for k in range(6000):
        fn = (ra / (ra + eps)) * eps * (la - logmv(kernel, ln_kernel, g/eps))
        f += om * (fn - f)
        gn = (rb / (rb + eps)) * eps * (lb - logmv(kernel.T, ln_kernel.T, f/eps))
        g += om * (gn - g)
        aa, bb = np.exp(la - f / ra).sum(), np.exp(lb - g / rb).sum()
        h = (np.log(aa) - np.log(bb)) / (1.0 / ra + 1.0 / rb)
        f += h
        g -= h
        if k % 6 == 5:
            da = logmv(kernel, ln_kernel, g/eps) + f/eps - (la - f/ra)
            db = logmv(kernel.T, ln_kernel.T, f/eps) + g/eps - (lb - g/rb)
            err = max(np.max(np.abs(da)), np.max(np.abs(db)))
            if err < 3e-6:
                break
            if not np.isfinite(err) or err > 2.5*best:
                f, g = goodf.copy(), goodg.copy()
                om = 1 + 0.65*(om - 1)
            elif err < best:
                best = err
                goodf, goodg = f.copy(), g.copy()
    return {"f": f, "g": g}
