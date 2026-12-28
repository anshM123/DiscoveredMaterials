"""sample.py element nthreads : relax the contact with MACE, then label thermally displaced snapshots"""
import sys,time,torch; el=sys.argv[1]; torch.set_num_threads(int(sys.argv[2]))
from coin import *; from structure_phonons import mace
from ase.io import write; from ase.optimize import FIRE
from ase.constraints import FixAtoms
a,e=make(el); s=np.array(a.get_chemical_symbols()); M=s==el; calc=mace("float32"); a.calc=calc; p0=a.positions.copy(); x=0.;lo=hi=None
for _ in range(6):
    a.positions[:]=p0; a.positions[M,2]+=x; f=a.get_forces()[M,2].sum()
    if f>0: lo=x
    else: hi=x
    x=(lo+hi)/2 if lo is not None and hi is not None else x+(.25 if f>0 else -.25)
a.positions[:]=p0; a.positions[M,2]+=x; o=FIRE(a,logfile=None,maxstep=.1); o.run(fmax=.03,steps=60); a.wrap(eps=1e-3)
print(el,"relaxed gap shift %.2f fmax %.3f steps %d"%(x,np.linalg.norm(a.get_forces(),axis=1).max(),o.nsteps),flush=True); write(f"{el}_relaxed.extxyz",a)
rng=np.random.default_rng(0); P=[a.positions.copy()];F=[a.get_forces()];E=[a.get_potential_energy()]; p=a.positions.copy()
kD=dict(C=(6*np.pi**2*0.1763)**(1/3),M=(6*np.pi**2*4/A0[el]**3)**(1/3)); u0=dict(C=.045,M=dict(Pt=.065,Au=.09,Pb=.17,Al=.10,Cu=.085,Ni=.07)[el])   # rms per axis at 300 K
def field(k,n=250):
    q=rng.normal(size=(n,3)); q*=(rng.random(n)*k/np.linalg.norm(q,axis=1))[:,None]; return np.sqrt(2./n)*np.cos(p@q.T+rng.random(n)*2*np.pi)@rng.normal(size=(n,3))
t=time.time()
for i in range(44):
    T=[100,300,500,800][i%4]; u=np.where(M[:,None],field(kD["M"])*u0["M"],field(kD["C"])*u0["C"])*np.sqrt(T/300); a.positions[:]=p+u
    F.append(a.get_forces()); P.append(a.positions.copy()); E.append(a.get_potential_energy())
    if i%11==10: np.savez(f"{el}_train.npz",P=P,F=F,E=E,p0=p,cell=a.cell[:],M=M); print(el,i+1,"%.1f s each"%((time.time()-t)/(i+1)),flush=True)
