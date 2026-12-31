"""exact elastic flux in place of the formula, outer half contact resistances taken off (N), the entry's inelastic part and electron step unchanged"""
import sys,glob,pickle,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/home/user/DiscoveredMaterials/tbc","."]
import numpy as np, structure_model as m, ep2; from predict import G_ep
W=m.W
def loadX(o,nk):
    q=[np.load(f) for f in sorted(glob.glob(f"{o}/X_{nk}_*.npz"))]; n=max(x["X"].shape[1] for x in q); q=[x for x in q if x["X"].shape[1]==n]; return q[0]["f"],sum(x["X"] for x in q),float(q[0]["A"])
def flux(o,nk):
    f,X,A=loadX(o,nk); return np.interp(W/2/np.pi/1e12,np.r_[0,f],np.r_[0,X[0]],right=0)/(2*np.pi*A*1e-20)
def half(s,c,T):
    h=.5/s.G_rad(T)
    if s.metal and c.Reph is not None and c.Reph.metals and c.Reph.metals[0][1] is None: return max(h-1/G_ep(c.Reph.metals[0][0],T),0.)   # rest was taken off in the electron step
    return h
def curve(d,c,T,N=True):
    g=m.conductance(d["SL"],d["SR"],d["sol"],d["th"],[c],T); return 1/(1/g-(half(d["sol"][0],c,T)+half(d["sol"][-1],c,T) if N else 0))/1e6
if __name__=="__main__":
    o,pk,nk=sys.argv[1:4]; ref=[float(x) for x in sys.argv[4].split(",")]; Ts=[float(x) for x in sys.argv[5].split(",")]
    d=pickle.load(open(pk,"rb")); c=[x for x in ep2.upd(d) if x is not None][0]; old=[ep2.G(d,T,[c]) for T in Ts]; c.Mel=flux(o,nk); el=[c.parts(T)[0]/1e6 for T in Ts]
    for n,v in(("measured",ref),("entry 2",old),("exact elastic only",el),("+ inelastic, electrons",[curve(d,c,T,False) for T in Ts]),("+ temperature corr.",[curve(d,c,T) for T in Ts])): print("%-24s"%n," ".join("%4.0f(%+3.0f%%)"%(x,100*(x/r-1)) for x,r in zip(v,ref)))
