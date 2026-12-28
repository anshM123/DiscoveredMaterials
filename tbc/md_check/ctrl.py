"""contact coupling S and its 300 K modulation: MACE against the stand-in, same displacements"""
import sys,torch; torch.set_num_threads(2); el=sys.argv[1]
from sur2 import *; from coin import A0; from ase.io import read; sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..')); from structure_phonons import mace
z=np.load(f"{el}_train.npz"); s=Sur2(z["p0"],z["cell"],z["M"],A0[el]/np.sqrt(2)); s.w=torch.tensor(np.load(f"{el}_v.npz")["w"]); M=z["M"]; p0=z["p0"]; a=read(f"{el}_relaxed.extxyz"); a.calc=mace("float32"); s.KW=0.
def fm(p): a.positions[:]=p; return a.get_forces()
fs=lambda p: s.forces(torch.tensor(p))[0].numpy()
rng=np.random.default_rng(5); r=[]; zz=p0[:,2]; lo=(~M)&(zz>zz[~M].max()-6)
hot=np.load(f"{el}_act1.npz")["P"]; 
for k in range(4):
    u=np.zeros_like(p0); u[lo]=rng.choice([-.02,.02],size=(lo.sum(),3)); h=hot[1+2*k]
    R=[]
    for f in(fm,fs):
        c=((f(p0+u)-f(p0-u))/.04)[M]; d=((f(h+u)-f(h-u))/.04)[M]; R+=[c,d-c]
    r.append([(R[0]**2).sum(),(R[2]**2).sum(),(R[1]**2).sum(),(R[3]**2).sum(),(R[0]*R[2]).sum()])
r=np.mean(r,0); print(f"CTRL {el}: coupling stand-in/MACE {r[1]/r[0]:.2f} (correlation {r[4]/np.sqrt(r[0]*r[1]):.2f}); modulation/coupling MACE {r[2]/r[0]:.2f} stand-in {r[3]/r[1]:.2f}",flush=True)
