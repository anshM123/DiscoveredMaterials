"""candidates on ALL data already seen (development set). A: t/(1+t); B: t/(1+t/4)^2 capped; C: full random-bond average, capped at its own maximum"""
import sys,os,io,contextlib,pickle,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"/home/user/DiscoveredMaterials/tbc"); sys.argv=["x","0","99"]
import numpy as np, inspect, structure_model as m; from rmt import f as full
W=m.W; _TT=np.logspace(-3,4,3000)
RR=np.linspace(0.001,1,60); FM=np.array([np.maximum.accumulate(full(_TT,r)) for r in RR])
from scipy.interpolate import RegularGridInterpolator
_I=RegularGridInterpolator((RR,np.log(_TT)),FM,bounds_error=False,fill_value=None)
MODE="A"
def passage(t,M1,M2):
    if MODE=="A": return t/(1+t)
    if MODE=="B": u=np.minimum(t,4.); return u/(1+u/4)**2
    r=np.divide(np.minimum(M1,M2),np.maximum(M1,M2),out=np.full_like(W,.001),where=np.maximum(M1,M2)>0)
    return _I(np.c_[np.clip(r,.001,1),np.log(np.clip(np.broadcast_to(t,W.shape),1e-3,1e4))])*np.where(t<1e-3,t/1e-3,1)
src=inspect.getsource(m.Contact.__init__); assert "f = f + c * t / (1 + t)" in src
src=src.replace("f = f + c * t / (1 + t)","f = f + c * passage(t, M1, M2)"); import textwrap; ns=m.__dict__; ns["passage"]=passage; loc={}; exec(textwrap.dedent(src),ns,loc); m.Contact.__init__=loc["__init__"]
import ep2
s4=open("score4.py").read(); i=s4.index('t="t2/pk/"'); j=s4.index("if __name__!="); exec(s4[i:j])
LIT=[(f,T,r) for f,T,r in R if not(f.startswith("tkF/sap_Au") or f.startswith("pk"))]
P=dict(dia_TiN=(500,550),dia_HfN=(150,150),SiC_TiN=(230,230),SiC_HfN=(170,230),Ge_TiN=(200,200),MgO_TiN=(550,550),sap_TiN=(350,350),sap_HfN=(140,140),AlN_TiN=(450,800),AlN_HfN=(170,300),GaN_HfN=(170,300),sap_Au=(60,70),sap_Cu_100=(180,180),MgO_Al=(500,500))
def ups(d):
    c=ep2.upd(d); return c
def run(md):
    global MODE; MODE=md; a=[]
    for f,T,ref in LIT:
        d=pickle.load(open(f+".pkl","rb")); a.append((f.split("/")[-1]+"@%d"%T,ep2.G(d,T,ups(d)),ref,ref))
    for n,(lo,hi) in P.items():
        d=pickle.load(open(next(f"{q}/pk/{n}.pkl" for q in("t7","t5") if os.path.exists(f"{q}/pk/{n}.pkl")),"rb")); a.append((n,ep2.G(d,300,ups(d)),lo,hi))
    o=io.StringIO()
    with contextlib.redirect_stdout(o): exec(open("pubq.py").read(),globals())
    return a,o.getvalue()
if __name__=="__main__":
    Q={k:run(k) for k in "ABC"}
    print("%-14s %9s"%("contact","measured")+"".join("%6s"%k for k in Q))
    for z in zip(*[Q[k][0] for k in Q]): print("%-14s %4d-%4d"%(z[0][0],z[0][2],z[0][3])+"".join("%6.0f"%x[1] for x in z))
    for k in Q:
        a=Q[k][0]
        for nm,s in(("lit",a[:len(LIT)]),("blind",a[len(LIT):])):
            print(k,nm,"n",len(s),"within 20/30/50:",[sum(lo*(1-t)<=g<=hi*(1+t) for _,g,lo,hi in s) for t in(.2,.3,.5)],"mean ln %.2f rms %.2f"%(np.mean([np.log(g/np.sqrt(lo*hi)) for _,g,lo,hi in s]),np.sqrt(np.mean([np.log(g/np.sqrt(lo*hi))**2 for _,g,lo,hi in s]))))
        print(Q[k][1])
