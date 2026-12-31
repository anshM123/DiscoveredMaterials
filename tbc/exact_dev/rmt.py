"""N1 channels joined to N2 (r=N1/N2<=1) by random independent bonds X: transmission Tr 4XX+/(1+XX+)^2.
Share f(t,r) of the mismatch flux M=N1N2/(N1+N2) when the golden-rule flux is t M. Closed form from the Marchenko-Pastur resolvent."""
import numpy as np
def f(t,r):
    t=np.asarray(t,float); r=np.asarray(r,float); r=np.minimum(r,1/np.maximum(r,1e-300)); mu=t/(4*(1+r))          # mean eigenvalue of XX+
    b=1+mu*(1-r); g=2/(b+np.sqrt(b*b+4*r*mu))                                                                       # <1/(1+x)>: r mu g^2 + (1+mu(1-r)) g - 1 = 0
    # l-derivative of  r mu g^2 l + (l+mu(1-r)) g - 1 = 0 at l=1  -> <1/(1+x)^2> = -g'
    dg=-(r*mu*g*g+g)/(2*r*mu*g+b)
    return 4*(1+r)*(g+dg)
if __name__=="__main__":
    rng=np.random.default_rng(0)
    for r in (0.05,.3,.6,1.):
        N2=240; N1=int(r*N2); out=[]
        for t in (.1,.5,1,2,4,8,20,100):
            s2=t/(4*(N1+N2)); v=[]
            for _ in range(4):
                X=(rng.normal(size=(N1,N2))+1j*rng.normal(size=(N1,N2)))*np.sqrt(s2/2); x=np.linalg.eigvalsh(X@X.conj().T); v.append((4*x/(1+x)**2).sum())
            out.append("%.3f/%.3f"%(np.mean(v)*(N1+N2)/(N1*N2),f(t,N1/N2)))
        tt=np.logspace(-1,3,4000); q=f(tt,r); print("r=%.2f  brute/closed:"%r," ".join(out)," max %.3f at t=%.1f"%(q.max(),tt[q.argmax()]))
    print("old rule t/(1+t):"," ".join("%.3f"%(t/(1+t)) for t in (.1,.5,1,2,4,8,20,100)))
