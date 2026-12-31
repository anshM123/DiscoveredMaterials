"""N: the half contact (Sharvin) resistance 1/(2 G_rad) of the OUTER crystals taken off as well, as is done for interior layers; on a metal side only what the electron step has not already taken off. No constants."""
exec(open("cand.py").read().split('if __name__=="__main__"')[0]); MODE="A"
from predict import G_ep
_c=m.conductance
def left(s,con,T):
    h=.5/s.G_rad(T)
    if s.metal and con is not None and con.Reph is not None and con.Reph.metals:
        x=con.Reph.metals[0]
        if x[1] is None: return max(h-1/G_ep(x[0],T),0.)
    return h
OUT="both"
def cN(SL,SR,sol,th,con,T):
    g=_c(SL,SR,sol,th,con,T); real=[c for c in con if c is not None]
    if not real or ON==0: return g
    R=1/g-(left(sol[0],con[0],T) if ON in(1,2) else 0)-(left(sol[-1],con[-1],T) if ON in(1,3) else 0)
    return 1/max(R,.02/g)
m.conductance=cN
if __name__=="__main__":
    Q={}
    for ON in (0,1): Q[ON]=run("A")
    for z in zip(*[Q[k][0] for k in Q]): print("%-14s %4d-%4d"%(z[0][0],z[0][2],z[0][3])+"".join("%6.0f"%x[1] for x in z))
    for k in Q:
        a=Q[k][0]
        for nm,s in(("lit",a[:len(LIT)]),("blind",a[len(LIT):])):
            print("AN"[k],nm,"within 20/30/50:",[int(sum(lo*(1-t)<=g<=hi*(1+t) for _,g,lo,hi in s)) for t in(.2,.3,.5)],"mean ln %.2f rms %.2f"%(np.mean([np.log(g/np.sqrt(lo*hi)) for _,g,lo,hi in s]),np.sqrt(np.mean([np.log(g/np.sqrt(lo*hi))**2 for _,g,lo,hi in s]))))
        print(Q[k][1])
    for f in("t2/pk/Si111_Al","t5/pk/dia_TiN","t7/pk/MgO_Al","t7/pk/MgO_TiN","t7/pk/SiC_TiN"):
        d=pickle.load(open(f+".pkl","rb")); print(f,"G_rad MW",[(s.name,round(s.G_rad(300)/1e6)) for s in d["sol"]])
