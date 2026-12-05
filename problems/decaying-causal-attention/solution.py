import numpy as np
SOLVER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
METHOD = "Decay-local causal block GEMMs; bound omitted mass relative to self score via Cauchy-Schwarz."
def solve(inp):
    q,k,v,a,b = (inp[s] for s in ("Q","K","V","alpha","beta"))
    n=q.shape[0]
    result=np.empty_like(q)
    # The self logit lower-bounds the row's unnormalized mass. For d >= 0,
    # l(t,t-d) - l(t,t) <= ||q_t|| max_s ||k_s|| - <q_t,k_t> - alpha_t d^2.
    # Each omitted key has relative mass at most eps, so the error from
    # renormalizing is bounded by 2 * max|V| * n * eps per output coordinate.
    kmax=np.max(np.sqrt(np.sum(k*k,axis=1)))
    margin=kmax*np.sqrt(np.sum(q*q,axis=1))-np.sum(q*k,axis=1)
    eps = 1e-12/(max(1.,float(np.max(np.abs(v))))*2*n)
    r=int(np.ceil(np.sqrt(np.max((margin-np.log(eps))/a))))
    idx=np.arange(n)
    # Use dense GEMMs only on local row blocks and their causal key bands.
    for lo in range(0,n,24):
        hi=min(lo+24,n)
        start=max(0,lo-r)
        d=idx[lo:hi,None]-idx[None,start:hi]
        z=q[lo:hi]@k[start:hi].T
        z-=a[lo:hi,None]*(d*d)
        z-=b[lo:hi,None]*d
        z[d<0]=-np.inf
        z-=np.max(z,axis=1,keepdims=True)
        np.exp(z,out=z)
        result[lo:hi]=(z@v[start:hi])/np.sum(z,axis=1,keepdims=True)
    return result
