"""Exact harmonic (AGF) transmission of a SUPPLIED interface: bulk force constants of the two supplied crystals deep in the leads, finite-difference MACE force constants of the
supplied structure within ZF of the contact. exact.py fc <case dir> <out> <part> <parts> | exact.py run <case dir> <out> nk nw"""
import sys,os,time,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/home/user/DiscoveredMaterials/tbc","/tmp/claude-0/s/106580234782/scratchpad"]
import numpy as np; from ase import Atoms; from scipy.spatial import cKDTree
from gc05 import read; from redcell import reduce; from plane import plane
ZF,ZS,RC,H=8.5,16.5,6.6,.015
def setup(d):
    f=d+"/red.npz"
    a=read(d+"/interface.cif"); a.wrap(); b,n=reduce(a); l,r=read(d+"/left.cif"),read(d+"/right.cif"); L=[]
    for x in(l,r):
        x.wrap(); y=x.copy(); per=x.cell[2,2]; m=max(1,int(np.ceil(6.7/per))) ; c=b.cell.array.copy(); c[2]=[0,0,per]; fr=np.linalg.solve(c.T,x.positions.T).T; fr[:,:2]=np.mod(fr[:,:2]+1e-4,1)-1e-4; keep=[]
        for i in range(len(x)):
            for k in keep:
                e=fr[i]-fr[k]; e-=np.round(e)
                if x.numbers[i]==x.numbers[k] and np.linalg.norm(e@c)<.08: break
            else: keep.append(i)
        assert len(keep)*n==len(x),(len(keep),n,len(x)); L.append(Atoms(x.numbers[keep],scaled_positions=fr[keep],cell=c,pbc=True).repeat((1,1,m)))
    return b,n,L
def zc_of(b): return plane(b.positions[:,2],b.get_chemical_symbols())
def slab(b,zc):
    z=b.positions[:,2]; k=np.nonzero(np.abs(z-zc)<ZS)[0]; s=b[k]; c=b.cell.array.copy(); c[2]=[0,0,2*ZS+15]; s.positions[:,2]+=ZS+5-zc; s.set_cell(c); s.pbc=True; return s,k
def fd(s,idx,part=0,parts=1,log=""):
    import structure_phonons as sp; s=s.copy(); s.calc=sp.mace("float64",s.get_chemical_symbols()) ; p0=s.positions.copy(); out={}; t=time.time()
    for n,i in enumerate(idx):
        if n%parts!=part: continue
        F=np.zeros((3,len(s),3))
        for x in range(3):
            for g in(1,-1): s.positions[:]=p0; s.positions[i,x]+=g*H; F[x]-=g*s.get_forces()/(2*H)
        out[i]=F.transpose(1,0,2)                                   # [j][x_i][x_j]
        if log and n//parts%10==0: print(log,n,"/",len(idx),"%.0fs"%(time.time()-t),flush=True)
    return out
def basis(x):
    """translation classes of a bulk cell: class index per atom and representatives"""
    p=x.positions; c=x.cell.array; inv=np.linalg.inv(c); cl=-np.ones(len(x),int); rep=[]
    def key(i,j):
        t=p[j]-p[i]; f=(p+t)@inv; q=p@inv
        D=f[:,None]-q[None]; D-=np.round(D); d=np.linalg.norm(D@c,axis=2); m=d.argmin(1); return d.min(1).max()<.08 and (x.numbers[m]==x.numbers).all()
    for i in range(len(x)):
        for k,r in enumerate(rep):
            if x.numbers[i]==x.numbers[r] and key(r,i): cl[i]=k; break
        else: cl[i]=len(rep); rep.append(i)
    return cl,rep
SH=np.array([[i,j] for i in(-1,0,1) for j in(-1,0,1)])
def images(dv,cell,rc=RC):
    """nearest lateral images of dv (split equally among equidistant ones) within rc"""
    a=cell[:2,:2]; f=np.linalg.solve(a.T,dv[:2]); f-=np.round(f); c=(f+SH)@a; r=np.sqrt((c**2).sum(1)+dv[2]**2); q=r<r.min()+2e-2
    return [(np.r_[v,dv[2]],1/q.sum()) for v,g in zip(c,q) if g] if r.min()<rc else []
if __name__=="__main__":
    mode,d,o=sys.argv[1:4]; import torch; torch.set_num_threads(2); os.makedirs(o,exist_ok=True); b,n,L=setup(d); zc=zc_of(b); s,k=slab(b,zc); z=s.positions[:,2]-(ZS+5); idx=np.nonzero(np.abs(z)<ZF)[0]
    if mode=="fc":
        part,parts=int(sys.argv[4]),int(sys.argv[5]); print("cell area %.0f"%np.linalg.norm(np.cross(b.cell[0],b.cell[1])),"x%d"%n,"slab",len(s),"displaced",len(idx),"lead cells",[len(x) for x in L],[round(x.cell[2,2],2) for x in L],flush=True)
        if part<2:
            x=L[part]; m=max(1,int(np.ceil(16/x.cell[2,2]))); y=x.repeat((1,1,m)); cl,rep=basis(x); F=fd(y,rep); print("lead",part,"classes",len(rep),"super",len(y),flush=True)
            np.savez(f"{o}/lead{part}.npz",cl=cl,rep=rep,pos=y.positions,cell=y.cell.array,F=np.array([F[r] for r in rep]))
        F=fd(s,idx,part,parts,f"part{part}"); np.savez(f"{o}/fd{part}.npz",i=np.array(list(F)),F=np.array(list(F.values()))); print("FCDONE",flush=True)
