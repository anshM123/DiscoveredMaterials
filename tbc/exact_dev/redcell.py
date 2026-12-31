"""smallest lateral repeat of a supplied interface: keep translations (common to all atoms, tol) and return the reduced cell"""
import numpy as np
from ase import Atoms
def reduce(a,tol=.03):
    a=a.copy(); a.wrap(); L=a.cell.lengths(); p=a.positions; Z=a.numbers; from scipy.spatial import cKDTree
    def tree(e): q=np.nonzero(Z==e)[0]; return q
    e=min(set(Z),key=lambda e:(Z==e).sum()); z0=p[Z==e][:,2]; i0=np.nonzero(Z==e)[0][0]
    cand=[j for j in np.nonzero(Z==e)[0] if abs(p[j,2]-p[i0,2])<tol]; box=np.array([L[0],L[1],1e4]); sh=np.array([0,0,50.])
    T={x:cKDTree((np.mod(p[Z==x]+[0,0,0],box)+0)%box,boxsize=box) for x in set(Z)}; ts=[]
    for j in cand:
        t=p[j]-p[i0]; t[2]=0
        if all((T[x].query(np.mod(p[Z==x]+t,box))[0]<tol).all() for x in set(Z)): ts.append(t[:2]-np.round(t[:2]/L[:2])*L[:2])
    ts=np.array(ts); V=[t for t in np.r_[ts,[[L[0],0]],[[0,L[1]]]] if np.hypot(*t)>.1]; V+= [-v for v in V]
    V=sorted(V,key=lambda v:np.hypot(*v)); v1=V[0]; A0=L[0]*L[1]/len(ts)
    v2=min((v for v in V if abs(abs(v1[0]*v[1]-v1[1]*v[0])-A0)<.02*A0),key=lambda v:np.hypot(*v)); 
    if v1[0]*v2[1]-v1[1]*v2[0]<0: v2=-v2
    M=np.array([[v1[0],v1[1],0],[v2[0],v2[1],0],[0,0,a.cell[2,2]]]); f=np.linalg.solve(M.T,p.T).T; f[:,:2]=np.mod(f[:,:2]+1e-4,1)-1e-4; keep=[]; seen={}
    for i in np.lexsort((f[:,1],f[:,0],p[:,2])):
        for k in seen.get((Z[i],round(p[i,2]/.5)),[])+seen.get((Z[i],round(p[i,2]/.5)-1),[]):
            d=f[i]-f[k]; d[:2]-=np.round(d[:2])
            if np.linalg.norm(d@M)<2*tol+.02: break
        else: keep.append(i); seen.setdefault((Z[i],round(p[i,2]/.5)),[]).append(i)
    b=Atoms(Z[keep],scaled_positions=f[keep],cell=M,pbc=True); return b,len(ts)
if __name__=="__main__":
    import sys; sys.path.insert(0,"/home/user/DiscoveredMaterials/tbc"); from gc05 import read
    for x in sys.argv[1:]:
        a=read(x+"/interface.cif"); b,n=reduce(a); print(x.split("/")[-1],len(a),"->",len(b),"x",n,"ok" if len(b)*n==len(a) else "MISMATCH","cell",b.cell.lengths().round(2),"angle %.0f"%b.cell.angles()[2],"area %.0f"%(a.cell[0,0]*a.cell[1,1]/n),flush=True)
