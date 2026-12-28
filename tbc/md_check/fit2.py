import sys,time,torch; torch.set_num_threads(int(sys.argv[2])); el=sys.argv[1]
from sur2 import *; from coin import A0
Z=[np.load(f) for f in sys.argv[3:]]; z=Z[0]; s=Sur2(z["p0"],z["cell"],z["M"],A0[el]/np.sqrt(2)); t=time.time()
D=[];F=[]
for q in Z:
    for P,f in zip(q["P"],q["F"]): D.append(s.design(P)); F.append(f.reshape(-1))
n=len(D); M=np.repeat(z["M"],3); fix=np.repeat(z["p0"][:,2]<z["p0"][~z["M"],2].min()+.9,3); hold=np.arange(n)%6==5; A=np.array(D); B=np.array(F); print(el,"configs",n,"basis",A.shape[2],"%.0f s"%(time.time()-t))
w=1/np.sqrt(np.array([ (b**2).mean() for b in B])+.05)
X=(A[~hold][:,~fix]*w[~hold,None,None]).reshape(-1,A.shape[2]); Y=(B[~hold][:,~fix]*w[~hold,None]).reshape(-1); sc=np.sqrt((X**2).mean(0))+1e-12; X=X/sc
G=X.T@X; c=X.T@Y; lam=1e-7*np.trace(G)/len(G); k=np.linalg.solve(G+lam*np.eye(len(G)),c)/sc
zc=z["p0"][:,2]; top=zc[~z["M"]].max(); near=np.repeat(np.abs(zc-top-1.)<1.8,3)
for nm,h in(("train",~hold),("held out",hold)):
    e=A[h]@k-B[h]; print(nm,"  ".join("%s err/size %.3f/%.3f = %.0f%%"%(l,np.sqrt((e[:,q]**2).mean()),np.sqrt((B[h][:,q]**2).mean()),100*np.sqrt((e[:,q]**2).mean()/(B[h][:,q]**2).mean())) for l,q in(("C",~M&~fix),("metal",M),("contact C",near&~M),("contact metal",near&M))))
np.savez(f"{el}_v.npz",w=k)
