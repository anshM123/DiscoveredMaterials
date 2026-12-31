"""exrun.py <case dir> <out> nk nw fmax part parts : transmission of the supplied contact from the stored force constants"""
import sys; from exact import *; import scipy.linalg as sl
U=9.82269385e13
def build(d,o):
    b,n,L=setup(d); zc=zc_of(b); s,k=slab(b,zc); zs=s.positions[:,2]-(ZS+5); cell=b.cell.array; m=b.get_masses()
    Fd={}; 
    for f in sorted(os.listdir(o)):
        if f.startswith("fd"):
            q=np.load(f"{o}/{f}"); Fd.update({int(i):x for i,x in zip(q["i"],q["F"])})
    assert set(Fd)==set(np.nonzero(np.abs(zs)<ZF)[0]); 
    # bulk: list of (vector, Phi) per class
    B=[]
    for p in(0,1):
        q=np.load(f"{o}/lead{p}.npz"); pos,c,rep,F=q["pos"],q["cell"],q["rep"],q["F"]; T=[]
        for a,r in enumerate(rep):
            v=[];f=[]
            for j in range(len(pos)):
                dv=pos[j]-pos[r]; dv[2]-=np.round(dv[2]/c[2,2])*c[2,2]
                for w,g in images(dv,c): v.append(w); f.append(F[a][j]*g)
            T.append((cKDTree(np.array(v)),np.array(f),np.array(v)))
        B.append((L[p],q["cl"],T))
    # atoms: periodic continuation of the crystals beyond the slab window
    def cont(p):
        x=L[p]; per=x.cell[2,2]; mask=(b.positions[:,2]<zc) if p==0 else (b.positions[:,2]>zc)
        # height offset of the file's crystal against the periodic cell, from an atom 10 A inside
        z=b.positions[:,2]; side=np.nonzero(mask)[0]; i=side[np.argmin(np.abs(np.abs(z[side]-zc)-11))]; inv=np.linalg.inv(x.cell.array); best=None
        near=side[np.abs(z[side]-z[i])<4]
        for j in np.nonzero(x.numbers==b.numbers[i])[0]:
            t=b.positions[i]-x.positions[j]; f=(b.positions[near]-t)@inv; D=f[:,None]-(x.positions@inv)[None]; D-=np.round(D); e=np.linalg.norm(D@x.cell.array,axis=2); g=e.min(1).max()
            if best is None or g<best[0]: best=(g,t)
        return best
    c0,c1=cont(0),cont(1); print("registry error of the leads %.3f %.3f A"%(c0[0],c1[0]),flush=True)
    per=[L[0].cell[2,2],L[1].cell[2,2]]; zz=b.positions[:,2]-zc
    lay=lambda q:np.unique(np.round(np.sort(zz[q]),2))
    lo=lay((zz<-ZF-2)&(zz>-ZS)); hi=lay((zz>ZF+2)&(zz<ZS)); g=np.diff(lo); z1=(lo[-1]+lo[-2])/2 if len(lo)>1 and g[-1]>.4 else lo[-2]-.02; i=np.nonzero(g>.4)[0][-1]; z1=(lo[i]+lo[i+1])/2; g=np.diff(hi); i=np.nonzero(g>.4)[0][0]; z2=(hi[i]+hi[i+1])/2
    P=[];Z=[];W=[];side=[];cl=[];fi=[]
    s_of={int(x):i for i,x in enumerate(k)}
    dev=np.nonzero((zz>z1)&(zz<z2))[0]
    def bulkcells(p,a,b_):
        x,c,_=B[p]; t=(c0,c1)[p][1]; pp=x.positions+t; pp[:,2]-=zc; out=[]
        for q in range(-40,41):
            y=pp[:,2]+q*per[p]; w=(y>a)&(y<b_)
            for j in np.nonzero(w)[0]: out.append((np.r_[pp[j,:2],y[j]],x.numbers[j],c[j]))
        return out
    def fit(p,c):
        """offset of the crystal averaged over the file's atoms on that side, 5 A or more from the contact"""
        x=L[p]; t=c[1].copy(); w=np.nonzero((np.abs(zz)>5)&(np.abs(zz)<ZS)&((zz>0)==(p==1)))[0]
        for _ in range(3): t=t+np.mean([site(p,b.positions[i],b.numbers[i],t)[1] for i in w],0)
        return (max(np.linalg.norm(site(p,b.positions[i],b.numbers[i],t)[1]) for i in w),t)
    def site(p,r,num,t):
        x=B[p][0]; f=(r-t-x.positions)@np.linalg.inv(x.cell.array); f-=np.round(f); u=f@x.cell.array; e=np.linalg.norm(u,axis=1); e[x.numbers!=num]=9; j=e.argmin(); return j,u[j]
    c0,c1=fit(0,c0),fit(1,c1); print("largest distance from a crystal site beyond 5 A: %.3f %.3f A"%(c0[0],c1[0]),flush=True)
    def snap(i):
        """crystal class and ideal position of a file atom; atoms far from any site keep their own position and need finite differences"""
        p=int(zz[i]>0); r=b.positions[i]; j,u=site(p,r,b.numbers[i],(c0,c1)[p][1]); q=np.linalg.norm(u)<.7
        if not q: assert abs(zz[i])<ZF,("no crystal site",i,zz[i],np.linalg.norm(u))
        return (np.r_[r[:2],zz[i]]-(u if q else 0),B[p][1][j] if q else -1)
    def cls(p,r,num):
        x,c,_=B[p]; t=(c0,c1)[p][1].copy(); f=(r+[0,0,zc]-t-x.positions)@np.linalg.inv(x.cell.array); f-=np.round(f); e=np.linalg.norm(f@x.cell.array,axis=1); e[x.numbers!=num]=9; return c[e.argmin()] if e.min()<.15 else -1
    grp={}
    def add(name,items):
        grp[name]=np.arange(len(P),len(P)+len(items))
        for r,nu,c,sd,f in items: P.append(r);Z.append(nu);cl.append(c);side.append(sd);fi.append(f)
    add("L1",[(r,nu,c,0,-1) for r,nu,c in bulkcells(0,z1-2*per[0],z1-per[0])]); add("L0",[(r,nu,c,0,-1) for r,nu,c in bulkcells(0,z1-per[0],z1)])
    sn={i:snap(i) for i in dev}; add("D",[(sn[i][0],b.numbers[i],sn[i][1],int(zz[i]>0),s_of[i] if i in s_of else -1) for i in dev])
    add("R0",[(r,nu,c,1,-1) for r,nu,c in bulkcells(1,z2,z2+per[1])]); add("R1",[(r,nu,c,1,-1) for r,nu,c in bulkcells(1,z2+per[1],z2+2*per[1])])
    P=np.array(P); Z=np.array(Z); from ase.data import atomic_masses; mass=atomic_masses[Z]; N=len(P); I=[];J=[];V=[];F=[]
    miss=0
    for i in range(N):
        for j in np.nonzero(np.abs(P[:,2]-P[i,2])<RC)[0]:
            for v,g in images(P[j]-P[i],cell):
                a,b_=fi[i],fi[j]
                if a in Fd and b_>=0: f=Fd[a][b_]*g; f=.5*(f+Fd[b_][a].T*g) if b_ in Fd else f
                elif b_ in Fd and a>=0: f=Fd[b_][a].T*g
                else:
                    if side[i]!=side[j]: continue
                    if cl[i]<0 or cl[j]<0: miss+=1; continue
                    t,ff,_=B[side[i]][2][cl[i]]; e,q=t.query(v)
                    if e>.12: miss+=1; continue
                    f=ff[q]
                if i==j and np.linalg.norm(v)<1e-6: continue
                I.append(i);J.append(j);V.append(v[:2]);F.append(f)
    I,J,V,F=np.array(I),np.array(J),np.array(V),np.array(F); print("atoms",{q:len(w) for q,w in grp.items()},"pairs",len(I),"missing bulk pairs",miss,"dev window %.1f..%.1f"%(z1,z2),flush=True)
    # acoustic sum rule on the diagonal (rows of the outermost cells are taken from their inner copies)
    D=np.zeros((N,3,3)); np.add.at(D,I,-F); D=.5*(D+D.transpose(0,2,1))
    def H(A,Bq,kk):
        ra={x:i for i,x in enumerate(A)}; rb={x:i for i,x in enumerate(Bq)}; M=np.zeros((len(A),len(Bq),3,3),complex); q=np.isin(I,A)&np.isin(J,Bq)
        np.add.at(M,([ra[x] for x in I[q]],[rb[x] for x in J[q]]),F[q]*np.exp(1j*V[q]@kk)[:,None,None])
        if A is Bq or np.array_equal(A,Bq):
            for x in A: M[ra[x],ra[x]]+=D[x]
        M/=np.sqrt(mass[A][:,None]*mass[Bq][None])[:,:,None,None]; return M.transpose(0,2,1,3).reshape(3*len(A),3*len(Bq))
    return grp,H,D,P,per,cell
def sgf(w2,h0,h1,eta):
    """surface GF; h1: coupling from a cell to the next one towards the bulk"""
    n=len(h0); E=(w2+1j*eta)*np.eye(n); a,b=h1,h1.conj().T; es=h0.copy(); e=h0.copy()
    for _ in range(60):
        lu=sl.lu_factor(E-e,check_finite=False); ga=sl.lu_solve(lu,a); gb=sl.lu_solve(lu,b); es=es+a@gb; e=e+a@gb+b@ga; a,b=a@ga,b@gb
        if max(abs(a).max(),abs(b).max())<1e-9: break
    return np.linalg.inv(E-es)
if __name__=="__main__":
    d,o,nk,nw,fmax,part,parts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
    grp,H,Dg,P,per,cell=build(d,o); L1,L0,D,R0,R1=[grp[x] for x in("L1","L0","D","R0","R1")]
    rec=2*np.pi*np.linalg.inv(cell[:2,:2]).T; g=(np.arange(nk)+.5)/nk-.5; ks=[]; wt=[]
    for x in g:
        for y in g:
            if any(np.allclose([-x,-y],q) for q in ks): wt[[np.allclose([-x,-y],q) for q in ks].index(True)]+=1; continue
            ks.append([x,y]); wt.append(1)
    A=abs(np.linalg.det(cell[:2,:2])); fr=(np.arange(nw)+.5)*fmax/nw; X=np.zeros((3,nw)); t=time.time()
    # leads: onsite blocks need complete rows, so L0 (its neighbours L1 and D are present) and R0 serve as the bulk cells
    for c,(kk,w) in enumerate(zip(ks,wt)):
        kk=np.array(kk)@rec; hL,hL1=H(L0,L0,kk),H(L0,L1,kk); hR,hR1=H(R0,R0,kk),H(R0,R1,kk); hD,vL,vR=H(D,D,kk),H(D,L0,kk),H(D,R0,kk); hD=.5*(hD+hD.conj().T); hL=.5*(hL+hL.conj().T); hR=.5*(hR+hR.conj().T)
        for i,f in enumerate(fr):
            if i%parts!=part: continue
            w2=(2*np.pi*f*1e12/U)**2; eta=1e-3*w2+1e-8; gL,gR=sgf(w2,hL,hL1,eta),sgf(w2,hR,hR1,eta); sL,sR=vL@gL@vL.conj().T,vR@gR@vR.conj().T
            G=np.linalg.inv((w2+1j*eta)*np.eye(len(hD))-hD-sL-sR); gaL,gaR=1j*(sL-sL.conj().T),1j*(sR-sR.conj().T); X[0,i]+=w*np.einsum("ij,ji->",gaL@G,gaR@G.conj().T).real/nk**2
            for q,(h,h1) in enumerate(((hL,hL1),(hR,hR1))):
                g1=gL if q==0 else gR; g2=sgf(w2,h,h1.conj().T,eta); sA,sB=h1@g1@h1.conj().T,h1.conj().T@g2@h1; G=np.linalg.inv((w2+1j*eta)*np.eye(len(h))-h-sA-sB)
                X[1+q,i]+=w*np.einsum("ij,ji->",1j*(sA-sA.conj().T)@G,1j*(sB-sB.conj().T)@G.conj().T).real/nk**2
            if c==0 and i<parts*3: print("k",c,"w",i,"%.0fs"%(time.time()-t),flush=True)
        print("k %d/%d %.0fs"%(c+1,len(ks),time.time()-t),flush=True)
    np.savez(f"{o}/X_{nk}_{nw}_{part}.npz",f=fr,X=X,A=A); print("XDONE",flush=True)
