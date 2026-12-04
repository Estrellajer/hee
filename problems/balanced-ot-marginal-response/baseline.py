import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"

def balance(a, b, kx, ky):
    # Matrix products only on the two 32x32 kernel factors; no dense 1024x1024 kernel.
    log_v = np.zeros_like(b)
    la, lb = np.log(a), np.log(b)
    for it in range(2000):
        u_log = la - np.log(kx@np.exp(log_v)@ky.T)
        f = lb - np.log(kx.T@np.exp(u_log)@ky)
        if float(np.max(np.abs(f-log_v))) <= 2.4e-9:
            return u_log, log_v
        w = 1.88 if it >= 3 else 1.0
        log_v += w*(f-log_v)
        log_v -= log_v.mean()
    raise ValueError("over-relaxed Sinkhorn did not converge")

def tangents(inp, kx, ky, lu, lv):
    u, v = np.exp(lu), np.exp(lv)
    a, b = inp["a"], inp["b"]
    rr, cc = u*(kx@v@ky.T), v*(kx.T@u@ky)
    root = np.sqrt(cc)
    def p(z):
        return u*(kx@(v*z)@ky.T)
    def pt(z):
        return v*(kx.T@(u*z)@ky)
    def op(w):
        z = w.reshape(b.shape)
        r = z - pt(p(z/root)/rr)/root + root*np.sum(z*root)
        return r.ravel()
    lin = LinearOperator((b.size,b.size),matvec=op,dtype=np.float64)
    aa, bb = [], []
    for da,db in zip(inp["da"],inp["db"]):
        y = ((db-pt(da/rr))/root).ravel()
        x, info = cg(lin, y, rtol=1.2e-10, atol=0.0, maxiter=1200)
        if info != 0:
            raise ValueError("CG did not converge")
        dv = x.reshape(b.shape)/root
        dv -= dv.mean()
        du = (da-p(dv))/rr
        aa.append(du)
        bb.append(dv)
    return np.stack(aa), np.stack(bb)

def solve(inp):
    kx = np.exp(-inp["metric"][0]*(inp["ax"][:, None]-inp["bx"][None, :])**2/inp["eps"])
    ky = np.exp(-inp["metric"][1]*(inp["ay"][:, None]-inp["by"][None, :])**2/inp["eps"])
    lu,lv = balance(inp["a"],inp["b"],kx,ky)
    tu,tv = tangents(inp,kx,ky,lu,lv)
    return {"lu":lu,"lv":lv,"tu":tu,"tv":tv}
