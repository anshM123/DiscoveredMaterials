"""stand-in potential with separate parameters for the two outer carbon layers, plus a distant wall on carbon displacements"""
from sur import *
class Sur2(Sur):
    WALL=.28; KW=30.
    def __init__(s,p0,cell,M,dMM):
        super().__init__(p0,cell,M,dMM); z=p0[:,2]; zc=z[~M].max(); d=zc-z; cl=np.where(M,9,np.where(d<.35,0,np.where(d<1.0,1,2))); s.x0=torch.tensor(p0); s.C=torch.tensor(~M)
        i,j,S=s.lst["CC"]; r=np.linalg.norm(p0[j]+S.numpy()-p0[i],axis=1); ci,cj=cl[i],cl[j]; near=r<1.95
        k=np.where(~near,3,np.where((ci==2)&(cj==2),2,np.where((ci==0)|(cj==0),0,1))); s.cc=[torch.tensor(np.nonzero(k==q)[0]) for q in range(4)]
        a=s.tri["CCC"]; c=cl[a[0].numpy()]; s.tri={**{k:v for k,v in s.tri.items() if k!="CCC"},**{"CCC%d"%q:tuple(t[torch.tensor(c==q)] for t in a) for q in range(3)}}
        s.g1=torch.linspace(1.25,1.9,8); s.g2=torch.linspace(2.0,2.9,6)
    def basis(s,x):
        B=[]; R={}
        i,j,S=s.lst["CC"]; r=(x[j]+S-x[i]).norm(dim=1)
        for q in range(4):
            g=s.g1 if q<3 else s.g2; h=(g[1]-g[0])*1.3; rr=r[s.cc[q]]; B.append(.5*(torch.exp(-((rr[:,None]-g)/h)**2)*(fc(rr,3.0)[:,None] if q==3 else 1.)).sum(0))
            if q<3: d=rr-1.545; B.append(torch.stack([(d**2).sum(),(d**4).sum()*10]))
        for k in("MC","MM"):
            i,j,S=s.lst[k]; r=(x[j]+S-x[i]).norm(dim=1); R[k]=r; g=s.gr[k]; h=g[1]-g[0]; B.append((torch.exp(-((r[:,None]-g)/h)**2)*fc(r,s.RC[k])[:,None]).sum(0)*(1. if k=="MC" else .5))
        iM,jC,_=s.lst["MC"]; i2,_,_=s.lst["MM"]
        for l in(1.0,1.8,3.0):
            rm=torch.zeros(s.n).index_add(0,i2,torch.exp(-l*(R["MM"]-s.dMM))*fc(R["MM"],6.)); w=torch.exp(-l*(R["MC"]-2.1))*fc(R["MC"],5.); rc=torch.zeros(s.n).index_add(0,iM,w); q0=torch.zeros(s.n).index_add(0,jC,w)[s.C]
            for f in(0.,.5,1.5): q=(rm+f*rc)[s.M]; B.append(torch.stack([torch.sqrt(q).sum(),(q**2).sum()*.05,(q**1.5).sum()*.1]))
            B.append(torch.stack([torch.sqrt(q0+1e-4).sum(),(q0**2).sum()]))
        for k,(a,b,c,v,w) in s.tri.items():
            cc=k[:3]=="CCC"; r1=1.545 if k[:2]=="CC" else 2.15; r2=1.545 if k[0]+k[2]=="CC" else 2.15
            u,t=x[b]+v-x[a],x[c]+w-x[a]; ru,rt=u.norm(dim=1),t.norm(dim=1); co=(u*t).sum(1)/ru/rt+1/3; du,dt=ru-r1,rt-r2
            W=(1. if k[:2]=="CC" else fc(ru,3.4,1.0))*(1. if k[0]+k[2]=="CC" else fc(rt,3.4,1.0))
            B.append(torch.stack([(W*co).sum(),(W*co**2).sum(),(W*co**3).sum(),(W*co**4).sum(),(W*co*(du+dt)).sum(),(W*co**2*(du+dt)).sum(),(W*du*dt).sum(),(W*co*du*dt).sum(),(W*co*(du-dt)).sum()]))
        return torch.cat(B)
    def forces(s,x):
        x=x.detach().requires_grad_(True); u=((x-s.x0)[s.C]**2).sum(1).add(1e-12).sqrt(); wall=.5*s.KW*((u-s.WALL).clamp(min=0)**2).sum(); s.wall=float(wall); e=(s.basis(x)*s.w).sum()+wall; g,=torch.autograd.grad(e,x); return -g,float(e)
