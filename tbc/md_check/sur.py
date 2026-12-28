"""linear-in-parameters surrogate potential (pair splines + embedded density + three-body) fitted to MACE forces, and its molecular dynamics"""
import numpy as np, torch
from ase import Atoms; from ase.neighborlist import neighbor_list
torch.set_default_dtype(torch.float64)
def fc(r,rc,w=.8): x=((r-(rc-w))/w).clamp(0,1); return 1-x*x*x*(10-15*x+6*x*x)
class Sur:
    RC={"CC":3.0,"MC":5.0,"MM":6.0}
    def __init__(s,p0,cell,M,dMM):
        s.M=torch.tensor(M); s.cell=torch.tensor(cell); n=len(M); s.n=n; at=Atoms("H"*n,positions=p0,cell=cell,pbc=[1,1,0])
        i,j,S,d=neighbor_list("ijSd",at,6.8); m=M; s.lst={}
        for k,(ci,cj) in dict(CC=(0,0),MC=(1,0),MM=(1,1)).items():
            q=(m[i]==ci)&(m[j]==cj)&(d<s.RC[k]+.7)
            if k!="MC": q&=(i<j)|((i==j)&((S@[1,1.37,0])>0)) if False else q
            s.lst[k]=(torch.tensor(i[q]),torch.tensor(j[q]),torch.tensor(S[q]@cell))
        s.dMM=dMM
        # triplets around every atom from its bonded neighbours (fixed topology)
        rb={(0,0):1.95,(1,0):2.9,(0,1):2.9,(1,1):dMM*1.2}; T={k:[] for k in("CCC","CCM","CMM","MCC","MCM")}
        nb=[[] for _ in range(n)]
        for a,b,v,dd in zip(i,j,S@cell,d):
            if dd<rb[(int(m[a]),int(m[b]))]: nb[a].append((b,v))
        for a in range(n):
            for x in range(len(nb[a])):
                for y in range(x+1,len(nb[a])):
                    (b,v),(c,w)=nb[a][x],nb[a][y]
                    if m[b] and not m[c]: b,v,c,w=c,w,b,v
                    k=("M" if m[a] else "C")+"".join("M" if m[q] else "C" for q in(b,c))
                    if k in T: T[k].append((a,b,c,v,w))
        s.tri={k:(torch.tensor([t[0] for t in L]),torch.tensor([t[1] for t in L]),torch.tensor([t[2] for t in L]),torch.tensor(np.array([t[3] for t in L])),torch.tensor(np.array([t[4] for t in L]))) for k,L in T.items() if L}
        s.gr=dict(CC=torch.linspace(1.3,2.9,9),MC=torch.linspace(1.7,4.8,14),MM=torch.linspace(dMM*.82,5.7,15)); s.w=None
    def basis(s,x):
        """vector of basis energies"""
        B=[]; R={}
        for k,(i,j,S) in s.lst.items():
            r=(x[j]+S-x[i]).norm(dim=1); R[k]=r; g=s.gr[k]; h=(g[1]-g[0])*1.0
            B.append((torch.exp(-((r[:,None]-g)/h)**2)*fc(r,s.RC[k])[:,None]).sum(0)*(1. if k=="MC" else .5))
        iM,jC,_=s.lst["MC"]; i2,j2,_=s.lst["MM"]; nC=[]
        for l in(1.0,1.8,3.0):
            rm=torch.zeros(s.n).index_add(0,i2,torch.exp(-l*(R["MM"]-s.dMM))*fc(R["MM"],6.)); rc=torch.zeros(s.n).index_add(0,iM,torch.exp(-l*(R["MC"]-2.1))*fc(R["MC"],5.)); 
            for f in(0.,.5,1.5):
                q=(rm+f*rc)[s.M]; B.append(torch.stack([torch.sqrt(q).sum(),(q**2).sum()*.05,(q**1.5).sum()*.1]))
            q=torch.zeros(s.n).index_add(0,jC,torch.exp(-l*(R["MC"]-2.1))*fc(R["MC"],5.))[~s.M]; B.append(torch.stack([torch.sqrt(q+1e-4).sum(),(q**2).sum()]))
        r0=dict(C=1.545,M=2.15)
        for k,(a,b,c,v,w) in s.tri.items():
            u,t=x[b]+v-x[a],x[c]+w-x[a]; ru,rt=u.norm(dim=1),t.norm(dim=1); co=(u*t).sum(1)/ru/rt+1/3
            du=ru-(1.545 if k[:2]=="CC" else 2.15); dt=rt-(1.545 if k[0]+k[2]=="CC" else 2.15); cu=1. if k[:2]=="CC" else fc(ru,3.4,1.0); ct=1. if k[0]+k[2]=="CC" else fc(rt,3.4,1.0); W=cu*ct
            B.append(torch.stack([(W*co).sum(),(W*co**2).sum(),(W*co**3).sum(),(W*co**4).sum(),(W*co*(du+dt)).sum(),(W*co**2*(du+dt)).sum(),(W*du*dt).sum(),(W*co*du*dt).sum(),(W*co*(du-dt)).sum()]))
        return torch.cat(B)
    def design(s,P):
        x=torch.tensor(P,requires_grad=True); b=s.basis(x); out=[]
        for k in range(len(b)): g,=torch.autograd.grad(b[k],x,retain_graph=True); out.append(-g.reshape(-1).numpy().copy())
        return np.array(out).T
    def forces(s,x):
        x=x.detach().requires_grad_(True); e=(s.basis(x)*s.w).sum(); g,=torch.autograd.grad(e,x); return -g,float(e)
