"""exact elastic transmission against the entry's formula for the same file"""
import sys,glob,pickle,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/home/user/DiscoveredMaterials/tbc","."]
import numpy as np, structure_model as m, ep2
o,pk,nk=sys.argv[1:4]; fs=sorted(glob.glob(f"{o}/X_{nk}_*.npz")); q=[np.load(f) for f in fs]; q=[x for x in q if x["X"].shape[1]==max(y["X"].shape[1] for y in q)]; f=q[0]["f"]; A=float(q[0]["A"]); X=sum(x["X"] for x in q)
d=pickle.load(open(pk,"rb")); c=[x for x in ep2.upd(d) if x is not None][0]; W=m.W; F=W/2/np.pi/1e12; hb,kB=1.054571817e-34,1.380649e-23
def G(Xi,T):
    w=2*np.pi*f*1e12; x=hb*w/kB/T; return np.sum(hb*w*x/T*np.exp(x)/(np.exp(x)-1)**2*Xi)*(w[1]-w[0])/(2*np.pi)/(A*1e-20)/1e6
g=lambda M,T:np.sum(m.HBAR*W*m.dfdT(W,T)*M)*m.DW/1e6
mm=lambda a,b:np.divide(a*b,a+b,out=np.zeros_like(a),where=a+b>0)
M=lambda y:np.array([y[(F>=a-(f[1]-f[0])/2)&(F<a+(f[1]-f[0])/2)].mean() for a in f])*2*np.pi*A*1e-20
s1,s2=c.s1,c.s2; 
if F[np.nonzero(s1.M)[0][-1]]<F[np.nonzero(s2.M)[0][-1]] and "Al" in s1.name: pass
print("THz    exact | crystal L exact/entry | crystal R exact/entry | mismatch  entry-elastic   (channels per cell)")
sw=abs(M(d["SL"].M)-X[1]).sum()>abs(M(d["SR"].M)-X[1]).sum()
SL,SR=(d["SR"],d["SL"]) if sw else (d["SL"],d["SR"])
mel=M(c.Mel); dm=M(mm(s1.M,s2.M)); k=max(1,len(f)//15)
for i in range(0,len(f)-k+1,k): j=slice(i,i+k); print("%4.1f %7.2f | %6.2f %6.2f | %6.2f %6.2f | %6.2f %6.2f"%(f[j].mean(),X[0][j].mean(),X[1][j].mean(),M(SL.M)[j].mean(),X[2][j].mean(),M(SR.M)[j].mean(),dm[j].mean(),mel[j].mean()))
for T in(100,200,300,500,700):
    el,lim,p=c.parts(T); print("T %d: exact elastic %.0f | entry elastic %.0f, mismatch %.0f, entry total %.0f | exact from its own channels: mismatch %.0f"%(T,G(X[0],T),el/1e6,g(mm(s1.M,s2.M),T),ep2.G(d,T,[c]),G(mm(X[1],X[2]),T)))
