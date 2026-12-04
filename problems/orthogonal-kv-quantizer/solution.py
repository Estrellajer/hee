import numpy as np
SOLVER="@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
METHOD="Signed row-scale breakpoint search, continuation-weighted orthogonal Procrustes, and basin hopping with joint Givens-code-scale refinement."
def exact_assign(z, level):
    mid=(level[:-1]+level[1:])/2
    # Positive scale breakpoints occur when z/scale crosses a code midpoint.
    # The residual is a quadratic on each interval; test its constrained minimizer.
    safe=np.where(mid==0,1,mid)
    br=z[:,:,None]/safe
    good=(br>0)&(mid!=0)
    br=np.where(good,br,1e20).reshape(len(z),-1)
    direction=np.where(mid>0,-1.,1.)
    dn=np.where(good,z[:,:,None]*np.diff(level)*direction,0).reshape(len(z),-1)
    dd=np.where(good,np.diff(level*level)*direction,0).reshape(len(z),-1)
    order=np.argsort(br,axis=1)
    first=np.where(z>=0,level[-1],level[0])
    a0=(first*z).sum(axis=1,keepdims=True)
    b0=(first*first).sum(axis=1,keepdims=True)
    a=np.concatenate((a0,a0+np.cumsum(np.take_along_axis(dn,order,axis=1),axis=1)),axis=1)
    b=np.concatenate((b0,b0+np.cumsum(np.take_along_axis(dd,order,axis=1),axis=1)),axis=1)
    b=np.maximum(b,1e-20)
    ordered=np.take_along_axis(br,order,axis=1)
    low=np.concatenate((np.zeros_like(a0),ordered),axis=1)
    high=np.concatenate((ordered,np.full_like(a0,1e20)),axis=1)
    opt=np.minimum(np.maximum(a/b,low),high)
    pos=np.argmax(2*a*opt-b*opt*opt,axis=1)
    scale=opt[np.arange(len(z)),pos]
    return np.searchsorted(mid,z/np.maximum(scale[:,None],1e-12))

def sweep(x,rt,level,s,rng,steps):
    z=x@rt
    angle=np.array([0.,-.011,.011,-.027,.027,-.06,.06,-.13,.13,-.27,.27,-.52,.52])
    sin=np.sin(angle)
    cos=np.cos(angle)
    mid=(level[:-1]+level[1:])/2
    d=z.shape[1]
    val=level[np.searchsorted(mid,z/s[:,None])]
    A=np.sum(z*val,axis=1)[:,None]
    B=np.sum(val*val,axis=1)[:,None]
    scale=s[:,None]
    sign=np.sign(scale)
    for step in range(steps):
        if step%3==0:
            leverage=np.sum(z*z,axis=0)
        i=int(rng.choice(d,p=leverage/np.sum(leverage))) if step%3==0 else int(rng.integers(d))
        j=int(rng.integers(d-1))
        j+=j>=i
        zi=z[:,i,None]*cos+z[:,j,None]*sin
        zj=z[:,j,None]*cos-z[:,i,None]*sin
        ui=z[:,i,None]
        uj=z[:,j,None]
        vi=val[:,i,None]
        vj=val[:,j,None]
        # Keep code assignments in untouched coordinates fixed during each angle search.
        # Refit both rotated coordinates and the common per-row scale together.
        ca=A-ui*vi-uj*vj
        cb=B-vi*vi-vj*vj
        t=scale
        for it in range(2):
            ci=level[np.searchsorted(mid,zi/t)]
            cj=level[np.searchsorted(mid,zj/t)]
            aa=ca+zi*ci+zj*cj
            bb=np.maximum(cb+ci*ci+cj*cj,1e-12)
            t=aa/bb
            t=sign*np.maximum(1e-9,sign*t)
        gain=np.sum(2*aa*t-bb*t*t,axis=0)
        k=int(np.argmax(gain))
        z[:,i]=zi[:,k]
        z[:,j]=zj[:,k]
        val[:,i]=ci[:,k]
        val[:,j]=cj[:,k]
        A=aa[:,k,None]
        B=bb[:,k,None]
        scale=t[:,k,None]
        ri=rt[:,i].copy()
        rj=rt[:,j].copy()
        rt[:,i]=ri*cos[k]+rj*sin[k]
        rt[:,j]=rj*cos[k]-ri*sin[k]
    return rt,scale[:,0]

def solve(inp):
    # Fit each activation block without using evaluation seeds or other inputs.
    # Carry the best unweighted reconstruction across continuation stages.
    x=np.array(inp)
    d=x.shape[1]
    _,_,vt=np.linalg.svd(x,full_matrices=False)
    rng=np.random.default_rng(636)
    best=1e300
    rel=np.sum(x*x,axis=1)
    rel=np.clip(rel/np.mean(rel),.08,12.)
    codespec=[[-1.,-.30,.33,1.],[-1.,-.40,.40,1.],[-.9,-.23,.32,1.]]+[[-1.,-.30,.33,1.]]*3
    for init,spec in enumerate(codespec+codespec[:4]):
        rt=vt.T.copy()
        if init==2:
            rt=rt@np.linalg.qr(np.eye(d)+.30*rng.normal(size=(d,d)))[0]
        if init==3:
            k=5
            rt[:,:k]=rt[:,:k]@np.linalg.qr(rng.normal(size=(k,k)))[0]
        level=np.array(spec)
        s=np.sqrt(np.mean(x*x,axis=1))
        if init>=4:
            rt=np.array(out["R"]).T
            level=np.asarray(out["levels"])
            s=np.array(out["scales"])
            if init in (5,6,7,8):
                rt=rt@np.linalg.qr(np.eye(d)+(.02+.02*(init-5) if init<8 else .09)*rng.normal(size=(d,d)))[0]
        for step in range(31 if init==9 else 111):
            if step in (50,92) or init==9 and step in (10,20):
                rt,s=sweep(x,rt,level,s,rng,73 if init<9 else 30)
            z=x@rt
            if step%(4 if init==9 else 10)==0:
                both=np.concatenate((z,-z),axis=0)
                c=exact_assign(both,level)
                l=level[c]
                den=(l*l).sum(axis=1)
                num=np.maximum(0,(both*l).sum(axis=1))
                gain=(num*num)/np.maximum(den,1e-20)
                neg=gain[len(x):]>gain[:len(x)]
                sgn=np.where(neg,-1.,1.)
                c=c[np.arange(len(x))+len(x)*neg]
            else:
                c=np.searchsorted((level[:-1]+level[1:])/2,z/s[:,None])
            l=level[c]
            mag=np.maximum(1e-10,sgn*(z*l).sum(axis=1)/np.maximum((l*l).sum(axis=1),1e-20))
            s=sgn*mag
            power=np.array([0.,.75,-.55,1.4,-.78,.82,-.36,.35,.50,0.])[init]*max(0,1-step/75)
            wtrow=rel**power
            cflat=c.ravel()
            wt=np.broadcast_to(s[:,None],c.shape)
            den=np.bincount(cflat,weights=(wt*wt*wtrow[:,None]).ravel(),minlength=4)
            num=np.bincount(cflat,weights=(wt*z*wtrow[:,None]).ravel(),minlength=4)
            proposed=np.where(den>0,num/np.maximum(den,1e-20),level)
            if np.all(np.diff(proposed)>0):
                level=proposed
            y=s[:,None]*level[c]
            u,ss,v=np.linalg.svd(x.T@(y*wtrow[:,None]),full_matrices=False)
            rt=u@v
            err=np.sum((x-y@rt.T)**2)
            if err<best:
                best=err
                out={'R':rt.T.tolist(),'levels':level.tolist(),'scales':s.tolist(),'codes':c.tolist()}
    return out
