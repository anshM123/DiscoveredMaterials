"""active.py el nthreads round : snapshots of the surrogate's own dynamics labelled with MACE"""
import sys,time,torch; el=sys.argv[1]; torch.set_num_threads(int(sys.argv[2])); rd=int(sys.argv[3])
from sur2 import *; from coin import A0; from ase.io import read
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
z=np.load(f"{el}_train.npz"); s=Sur2(z["p0"],z["cell"],z["M"],A0[el]/np.sqrt(2)); s.w=torch.tensor(np.load(f"{el}_v.npz")["w"]); M=s.M; n=s.n
mu=dict(Pt=195.08,Au=196.97,Pb=207.2,Al=26.98,Cu=63.55,Ni=58.69)[el]; ma=torch.where(M,torch.tensor(mu),torch.tensor(12.011))*103.6427; kB=8.617333e-5; x0=torch.tensor(z["p0"]); FX=x0[:,2]<x0[~M][:,2].min()+.9; snaps=[]; near=[]; last=-99; Ts=[80,300,300,450] if rd<3 else [450,600,600,800]
torch.manual_seed(100*rd)
for r in range(4):
    T=Ts[r]; x=x0.clone(); v=torch.randn(n,3)*torch.sqrt(2*kB*T/ma)[:,None]; dt=1.5; f,_=s.forces(x)
    last=-99; near=[]
    for k in range(1300 if rd<3 else 2200):
        v+=.5*dt*f/ma[:,None]; v[FX]=0; x=x+.5*dt*v; a=np.exp(-.004*dt); v=a*v+np.sqrt(1-a*a)*torch.sqrt(kB*T/ma)[:,None]*torch.randn(n,3); v[FX]=0; x=x+.5*dt*v; f,_=s.forces(x); v+=.5*dt*f/ma[:,None]
        bad=float((x-x0)[~M].abs().max())>.45
        if (k>100 and k%(170 if rd<3 else 330)==0) or bad: snaps.append(x.numpy().copy())
        d_=float((x-x0)[~M].abs().max())
        if rd>=3 and d_>.33 and len(near)<12 and k-last>15: near.append(k); last=k; snaps.append(x.numpy().copy())
        if bad: print("left the known region: T",T,"step",k,"C at z %.1f (contact at %.1f)"%(float(x0[~M][int((x-x0)[~M].abs().max(1)[0].argmax()),2]),float(x0[~M][:,2].max())),flush=True); break
from structure_phonons import mace
a=read(f"{el}_relaxed.extxyz"); a.calc=mace("float32"); P=[];F=[]; t=time.time()
for p in snaps:
    a.positions[:]=p; g=a.get_forces()
    if np.abs(g).max()<40: P.append(p); F.append(g)
np.savez(f"{el}_bct{rd}.npz",P=P,F=F); print(el,"round",rd,"kept",len(P),"of",len(snaps),"%.1f s each"%((time.time()-t)/len(snaps)),flush=True)
