"""faster exact transmission. fc: exact2.py fc <case> <out> part parts [threads]; run: exact2.py run <case> <out> nk nw fmax part parts"""
import sys; import exact; from exact import *; import exrun
ZF=exact.ZF=5.0; ZS=exact.ZS=14.0; exrun.ZF,exrun.ZS=ZF,ZS; SEP=2*RC+.3
def colour(p,cell,idx):
    """groups of atoms at least SEP apart (laterally periodic)"""
    inv=np.linalg.inv(cell[:2,:2]); left=list(idx); out=[]
    while left:
        g=[]; rest=[]
        for i in left:
            ok=True
            for j in g:
                dv=p[i]-p[j]; f=dv[:2]@inv; f-=np.round(f); c=(f+SH)@cell[:2,:2]
                if np.sqrt((c**2).sum(1).min()+dv[2]**2)<SEP: ok=False;break
            (g if ok else rest).append(i)
        out.append(g); left=rest
    return out
def nearest(p,cell,g):
    inv=np.linalg.inv(cell[:2,:2]); D=[]
    for j in g:
        dv=p-p[j]; f=dv[:,:2]@inv; f-=np.round(f); D.append(np.sqrt((((f[:,None]+SH[None])@cell[:2,:2])**2).sum(2).min(1)+dv[:,2]**2))
    return np.argmin(D,0)
def fd2(s,groups,h=.03,log=""):
    import structure_phonons as sp; s=s.copy(); s.calc=sp.mace("float32",s.get_chemical_symbols()); p0=s.positions.copy(); cell=s.cell.array; out={}; t=time.time()
    for n,g in enumerate(groups):
        F=np.zeros((3,len(s),3)); own=nearest(p0,cell,g)
        for x in range(3):
            for q in(1,-1): s.positions[:]=p0; s.positions[g,x]+=q*h; F[x]-=q*s.get_forces()/(2*h)
        for a,i in enumerate(g): out[i]=np.where((own==a)[:,None,None],F.transpose(1,0,2),0)
        if log and n%5==0: print(log,n,"/",len(groups),"%.0fs"%(time.time()-t),flush=True)
    return out
class Lead:
    """surface GF of a crystal in the lateral supercell, from its primitive lateral cell"""
    def __init__(s,build,p):
        grp,H,D,P,per,cell,(I,J,V,F),mass,Z=build; a0,a1=(grp["L0"],grp["L1"]) if p==0 else (grp["R0"],grp["R1"]); c=cell.copy(); c[2]=[0,0,per[p]]
        q=Atoms(Z[a0],positions=P[a0]-[0,0,P[a0][:,2].min()-.01],cell=c,pbc=True)
        # lateral translations of the crystal
        k0=np.nonzero(Z[a0]==Z[a0][0])[0]; inv=np.linalg.inv(cell[:2,:2]); T=[]; X=P[a0]
        for j in k0:
            t=X[j]-X[k0[0]]
            if abs(t[2])>.15: continue
            f=(X[:,:2]+t[:2])@inv; f=f[:,None]-(X[:,:2]@inv)[None]; f-=np.round(f); e=np.sqrt(((f@cell[:2,:2])**2).sum(2)+(X[:,2][:,None]-X[:,2][None])**2); e[Z[a0][:,None]!=Z[a0][None]]=9
            if e.min(1).max()<.15: T.append(t[:2])
        T=np.array(T); s.Nc=len(T); kap=-np.ones(len(a0),int); s.rep=[]
        for i in range(len(a0)):
            if kap[i]>=0: continue
            f=(X[i,:2]+T)@inv
            for t in f:
                u=t-X[:,:2]@inv; u-=np.round(u); e=np.sqrt(((u@cell[:2,:2])**2).sum(1)+(X[:,2]-X[i,2])**2); e[Z[a0]!=Z[a0][i]]=9; kap[e.argmin()]=len(s.rep)
            s.rep.append(a0[i])
        assert (kap>=0).all() and len(s.rep)*s.Nc==len(a0),(len(s.rep),s.Nc,len(a0))
        # supercell reciprocal vectors that are distinct for the primitive cell
        rec=2*np.pi*inv.T; tt=T-T[0]; s.G=[]; seen=set(); R=range(-12,13)
        for g in sorted(((i,j) for i in R for j in R),key=lambda x:np.hypot(*(np.array(x)@rec))):
            ph=np.exp(1j*tt@(np.array(g)@rec)); key=tuple(np.round(ph,2).real+0.)+tuple(np.round(ph,2).imag+0.); hit=False
            for h in s.G:
                if abs(np.exp(1j*tt@h[1])-ph).max()<.15: hit=True;break
            if not hit: s.G.append((g,np.array(g)@rec))
            if len(s.G)==s.Nc: break
        assert len(s.G)==s.Nc; s.G=np.array([h[1] for h in s.G]); s.kap=kap; s.a0=a0; m={x:i for i,x in enumerate(a0)}
        per_=P[a1][:,2].mean()-P[a0][:,2].mean(); s.e=[]
        for a,i in enumerate(s.rep):
            w=(I==i)
            for tgt,shift in((a0,0),(a1,per_)):
                z=w&np.isin(J,tgt)
                for j,v,f in zip(J[z],V[z],F[z]):
                    if shift==0: b=kap[m[j]]
                    else:
                        r=P[j]-[0,0,shift]; u=(r[:2]-X[:,:2])@inv; u-=np.round(u); e=np.sqrt(((u@cell[:2,:2])**2).sum(1)+(X[:,2]-r[2])**2); e[Z[a0]!=Z[j]]=9; b=kap[e.argmin()]
                    s.e.append((a,b,v,f/np.sqrt(mass[i]*mass[j]),shift!=0))
            s.e.append((a,a,np.zeros(2),D[i]/mass[i],False))
        s.dv=P[a0][:,None,:2]-P[a0][None,:,:2]; s.n=len(s.rep)
        s.ea,s.eb,s.ev,s.ef,s.es=[np.array(x) for x in zip(*s.e)]
    def blocks(s,q):
        M=np.zeros((2,s.n,s.n,3,3),complex); np.add.at(M,(s.es.astype(int),s.ea,s.eb),s.ef*np.exp(1j*s.ev@q)[:,None,None]); M=M.transpose(0,1,3,2,4).reshape(2,3*s.n,3*s.n); return .5*(M[0]+M[0].conj().T),M[1]
    def prepare(s,k): s.b=[s.blocks(k+g) for g in s.G]; s.ph=[np.exp(-1j*(-s.dv)@g)/s.Nc for g in s.G]
    def surface(s,w2,eta):
        n=len(s.a0); out=np.zeros((n,3,n,3),complex); ch=0.
        for (h,h1),ph in zip(s.b,s.ph):
            g=exrun.sgf(w2,h,h1,eta); g2=exrun.sgf(w2,h,h1.conj().T,eta); sA,sB=h1@g@h1.conj().T,h1.conj().T@g2@h1; Gm=np.linalg.inv((w2+1j*eta)*np.eye(len(h))-h-sA-sB); ch+=np.einsum("ij,ji->",1j*(sA-sA.conj().T)@Gm,1j*(sB-sB.conj().T)@Gm.conj().T).real
            out+=g.reshape(s.n,3,s.n,3)[s.kap][:,:,s.kap]*ph[:,None,:,None]
        return out.reshape(3*n,3*n),ch
def bld(d,o):
    src=open("exrun.py").read().split('if __name__=="__main__"')[0].replace("return grp,H,D,P,per,cell","return grp,H,D,P,per,cell,(I,J,V,F),mass,Z").replace("from exact import *","from exact import *\nimport exact"); ns={}; exec(src,ns); ns["ZF"],ns["ZS"]=ZF,ZS; return ns["build"](d,o)
def kpts(nk):
    g=(np.arange(nk)+.5)/nk-.5; ks=[];wt=[]
    for x in g:
        for y in g:
            h=[np.allclose([-x,-y],q) for q in ks]
            if any(h): wt[h.index(True)]+=1; continue
            ks.append([x,y]); wt.append(1)
    return np.array(ks),np.array(wt)/nk**2
if __name__=="__main__":
    import torch; mode,d,o=sys.argv[1:4]; os.makedirs(o,exist_ok=True)
    if mode=="fc":
        part,parts=int(sys.argv[4]),int(sys.argv[5]); torch.set_num_threads(int(sys.argv[6]) if len(sys.argv)>6 else 2); b,n,L=setup(d); zc=zc_of(b); s,k=exact.slab(b,zc); z=s.positions[:,2]-(ZS+5); idx=np.nonzero(np.abs(z)<ZF)[0]; gr=colour(s.positions,s.cell.array,idx)
        print("cell",b.cell.lengths().round(1),"x%d"%n,"slab",len(s),"displaced",len(idx),"groups",len(gr),"lead cells",[len(x) for x in L],flush=True)
        if part<2:
            import redcell; x=L[part]; m=max(1,int(np.ceil(13.5/x.cell[2,2]))); y=x.repeat((1,1,m)); cl,rep=basis(x); F=fd2(y,[[r] for r in rep]); print("lead",part,"classes",len(rep),"super",len(y),flush=True)
            np.savez(f"{o}/lead{part}.npz",cl=cl,rep=rep,pos=y.positions,cell=y.cell.array,F=np.array([F[r] for r in rep]))
        F=fd2(s,gr[part::parts],log=f"part{part}"); np.savez(f"{o}/fd{part}.npz",i=np.array(list(F)),F=np.array(list(F.values()),np.float32)); print("FCDONE",flush=True)
    else:
        nk,nw,fmax,part,parts=int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),int(sys.argv[7]),int(sys.argv[8]); B=bld(d,o); grp,H,Dg,P,per,cell=B[:6]; lL,lR=Lead(B,0),Lead(B,1); t=time.time(); print("lead primitive",lL.n,lL.Nc,lR.n,lR.Nc,flush=True)
        ks,wt=kpts(nk); rec=2*np.pi*np.linalg.inv(cell[:2,:2]).T; fr=(np.arange(nw)+.5)*fmax/nw; X=np.zeros((3,nw)); L0,Dv,R0=grp["L0"],grp["D"],grp["R0"]
        for c,(k,w) in enumerate(zip(ks,wt)):
            k=k@rec; lL.prepare(k); lR.prepare(k); hD=H(Dv,Dv,k); hD=.5*(hD+hD.conj().T); vL,vR=H(Dv,L0,k),H(Dv,R0,k)
            iL,iR=np.nonzero(abs(vL).max(1)>0)[0],np.nonzero(abs(vR).max(1)>0)[0]; vl,vr=vL[iL],vR[iR]
            for i in range(part,nw,parts):
                w2=(2*np.pi*fr[i]*1e12/exrun.U)**2; eta=1e-3*w2+1e-8; (gL,c1),(gR,c2)=lL.surface(w2,eta),lR.surface(w2,eta); sL,sR=vl@gL@vl.conj().T,vr@gR@vr.conj().T
                A=-hD.copy(); A[np.diag_indices(len(A))]+=w2+1j*eta; A[np.ix_(iL,iL)]-=sL; A[np.ix_(iR,iR)]-=sR; E=np.zeros((len(A),len(iR)),complex); E[iR,np.arange(len(iR))]=1; G=np.linalg.solve(A,E)[iL]
                X[:,i]+=w*np.array([np.einsum("ij,jk,kl,il->",1j*(sL-sL.conj().T),G,1j*(sR-sR.conj().T),G.conj(),optimize=True).real,c1,c2])
                if c==0 and i<3*parts: print("w",i,"%.0fs"%(time.time()-t),"device",len(Dv),flush=True)
            print("k %d/%d %.0fs"%(c+1,len(ks),time.time()-t),flush=True)
        np.savez(f"{o}/X_{nk}_{nw}_{part}.npz",f=fr,X=X,A=abs(np.linalg.det(cell[:2,:2]))); print("XDONE",flush=True)
