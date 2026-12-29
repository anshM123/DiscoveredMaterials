"""nemd.py element seed ps : heat current between thermostatted ends, classical dynamics of the surrogate"""
import sys,time,torch; torch.set_num_threads(1)
from sur2 import *; from coin import A0
el,seed,ps=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); Tm=float(sys.argv[4]) if len(sys.argv)>4 else 300.; dT=float(sys.argv[5]) if len(sys.argv)>5 else .5*Tm; hot=1 if seed%2==0 else -1
q0_=np.load(f"{el}_train.npz"); R=int(sys.argv[6]) if len(sys.argv)>6 else 1; q={"cell":q0_["cell"]*np.array([[R],[R],[1]]),"p0":np.concatenate([q0_["p0"]+i*q0_["cell"][0]+j*q0_["cell"][1] for i in range(R) for j in range(R)]),"M":np.tile(q0_["M"],R*R)}; s=Sur2(q["p0"],q["cell"],q["M"],A0[el]/np.sqrt(2)); s.w=torch.tensor(np.load(f"{el}_v.npz")["w"]); M=s.M; n=s.n
kB=8.617333e-5; ma=torch.where(M,torch.tensor(dict(Pt=195.08,Au=196.97,Pb=207.2,Al=26.98,Cu=63.55,Ni=58.69)[el]),torch.tensor(12.011))*103.6427; z=torch.tensor(q["p0"][:,2]); A=np.linalg.norm(np.cross(q["cell"][0],q["cell"][1]))
zl=sorted(set(z[M].numpy().round(0))); H=M&(z>z[M].max()-A0[el]/np.sqrt(3)*2.5); FX=z<z[~M].min()+.9; C=(~M)&(z<z[~M].min()+4.5)&~FX; th={"m":(H,Tm+hot*dT/2,1/250.),"c":(C,Tm-hot*dT/2,1/100.)}
torch.manual_seed(seed); dt=1.5 if el in("Al",) else 2.0; dt=min(dt,1.5); x=torch.tensor(q["p0"]).clone(); T0=torch.where(M,torch.tensor(Tm+hot*dT/2),torch.tensor(Tm-hot*dT/2)); v=torch.randn(n,3)*torch.sqrt(kB*T0*2/ma)[:,None]*.95; v-=(v*ma[:,None]).sum(0)/ma.sum()
v[FX]=0; f,e=s.forces(x); N=int(ps*1000/dt); Q=dict(m=0.,c=0.); wl=0; eq=int(.25*N); prof=torch.zeros(n); t=time.time(); log=[]
for k in range(N):
    v+=.5*dt*f/ma[:,None]; v[FX]=0; x=x+.5*dt*v
    for nm,(g,T,ga) in th.items():
        a=np.exp(-ga*dt); k0=.5*(ma[g,None]*v[g]**2).sum(); v[g]=a*v[g]+np.sqrt(1-a*a)*torch.sqrt(kB*T/ma[g])[:,None]*torch.randn(int(g.sum()),3); 
        if k>=eq: Q[nm]+=float(.5*(ma[g,None]*v[g]**2).sum()-k0)
    x=x+.5*dt*v; f,e=s.forces(x); wl+=s.wall>0; v+=.5*dt*f/ma[:,None]; v[FX]=0
    if k>=eq: prof+=(ma[:,None]*v**2).sum(1)/3/kB
    if k==200: print("%.1f ms/step"%((time.time()-t)/201*1e3),flush=True)
    if not np.isfinite(e) or float((x-torch.tensor(q['p0']))[~M].abs().max())>1.: print('blew up',k); sys.exit()
    if k>eq and (k-eq)%16000==0:      # every 24 ps: running profile, step at the contact and heat of each bath
        pr=prof/(k-eq+1); zc=float(z[~M].max()); zm=float(z[M].min()); tc=float(pr[(~M)&(z>zc-4.5)].mean()); tm=float(pr[M&(z<zm+5.5)].mean()); J_=.5*(Q['m']-Q['c'])*hot/((k-eq)*dt)/A*1.602e-19/1e-15/1e-20
        print('CUM t %.0f ps Qm %.4f Qc %.4f Tdia %.1f Tmet %.1f G_jump %.1f wall %.2f%%'%(k*dt/1e3,Q['m'],Q['c'],tc,tm,J_/(hot*(tm-tc))/1e6,100*wl/k),flush=True)
    if k>eq and (k-eq)%2000==0: log.append((Q['m'],Q['c'])); print('t %.1f ps running G_bath m %.0f c %.0f'%(k*dt/1e3,*(hot*c_*q_/((k-eq)*dt)/A*1.602e-19/1e-15/1e-20/dT/1e6 for c_,q_ in((1,Q['m']),(-1,Q['c'])))),flush=True)
prof/=N-eq; tt=(N-eq)*dt; print('energy balance (eV)',Q['m']+Q['c']); J=.5*(Q["m"]-Q["c"])*hot/tt/A*1.602e-19/1e-15/1e-20; L=[]
for g in(~M&~FX,M):
    for zz in sorted(set((z[g]/1.2).round().numpy())): h=g&((z/1.2).round()==zz); L.append((float(z[h].mean()),float(prof[h].mean()),bool(M[h][0])))
c=[l[1] for l in L if not l[2]]; m=[l[1] for l in L if l[2]]; core=lambda y:np.mean(y[2:-3]) if len(y)>6 else np.mean(y[1:-1])
Tc=np.mean(c[-4:]); Tmt=np.mean(m[1:4]); print(f"RES {el} seed {seed} T {Tm:.0f} J {J:.3e} Qm {Q['m']:.2f} Qc {Q['c']:.2f} eV | wall touched {100*wl/N:.2f}% of steps | G_bath {J/dT/1e6:.0f}  G_jump {J/(hot*(Tmt-Tc))/1e6:.0f} | T diamond {np.round(c)} metal {np.round(m)}",flush=True)
