import sys; import exact2 as e, numpy as np, time; from exact2 import exrun
B=e.bld("pub/al_gan_a","ex/algan"); grp,H,Dg,P,per,cell=B[:6]; k=np.zeros(2); L0,L1,D,R0,R1=[grp[x] for x in("L0","L1","D","R0","R1")]; f=5.; w2=(2*np.pi*f*1e12/exrun.U)**2; eta=1e-3*w2+1e-8
new=[e.Lead(B,0),e.Lead(B,1)]; [x.prepare(k) for x in new]; gn=[x.surface(w2,eta)[0] for x in new]
herm=lambda h:.5*(h+h.conj().T); go=[]; 
for a,b,x in((L0,L1,new[0]),(R0,R1,new[1])):
    h,h1=herm(H(a,a,k)),H(a,b,k); go.append(exrun.sgf(w2,h,h1,eta)); print("order same",np.array_equal(x.a0,a),"surface GF diff %.2e of %.2e"%(abs(go[-1]-gn[len(go)-1]).max(),abs(go[-1]).max()),flush=True)
    # residual of the surface equation g = (w2-h-h1 g h1+)^-1
    for n,g in(("old",go[-1]),("new",gn[len(go)-1])): r=((w2+1j*eta)*np.eye(len(h))-h-h1@g@h1.conj().T)@g-np.eye(len(h)); print("  ",n,"residual %.1e"%abs(r).max(),flush=True)
hD=herm(H(D,D,k)); vL,vR=H(D,L0,k),H(D,R0,k)
ev=np.linalg.eigvalsh(hD); print("device lowest w2 (THz^2)",(ev[:6]*(exrun.U/2/np.pi/1e12)**2).round(2))
for n,gl,gr in(("old/old",go[0],go[1]),("new/old",gn[0],go[1]),("old/new",go[0],gn[1]),("new/new",gn[0],gn[1])):
    sL,sR=vL@gl@vL.conj().T,vR@gr@vR.conj().T; G=np.linalg.inv((w2+1j*eta)*np.eye(len(hD))-hD-sL-sR); print(n,"T(5THz)=%.2f"%np.einsum("ij,ji->",1j*(sL-sL.conj().T)@G,1j*(sR-sR.conj().T)@G.conj().T).real,flush=True)
