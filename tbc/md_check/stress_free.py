"""stress-free twin of a crystal file: phonons at MACE's own zero-stress lattice, orientation kept"""
import sys,os,glob,pickle,hashlib,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
import numpy as np, structure_model as m, structure_phonons as sp
from gc05 import read
def relaxed(p):
    from ase.filters import FrechetCellFilter; from ase.optimize import LBFGS
    q=p.copy(); q.calc=sp.mace(); LBFGS(FrechetCellFilter(q),logfile=None).run(fmax=2e-3,steps=150); r=q.copy(); return r
def free(path):
    h=hashlib.sha1(open(path,"rb").read()).hexdigest()[:12]; f=f"free/{h}.pkl"
    if not os.path.exists(f):
        p=sp.primitive(read(path)); q=relaxed(p); F=np.linalg.solve(p.cell.array,q.cell.array); fp=sp.fingerprint(q); d=None
        for g in glob.glob("free/*.pkl"):
            try: o=pickle.load(open(g,"rb"))
            except Exception: continue
            if o["form"]==p.get_chemical_formula() and "fp" in o and o["fp"].shape==fp.shape and np.all(np.abs(o["fp"]-fp)<=4e-3*np.maximum(1,np.abs(fp))): d=o["d"]; break
        if d is None: d=sp._compute(q)
        pickle.dump(dict(d=d,F=F,fp=fp,form=p.get_chemical_formula(),dv=q.get_volume()/p.get_volume()-1),open(f+".t%d"%os.getpid(),"wb")); os.replace(f+".t%d"%os.getpid(),f)
    return pickle.load(open(f,"rb"))
if __name__=="__main__":
    import torch; torch.set_num_threads(2)
    for d in sys.argv[1:]:
        for k in("left","right"):
            try: r=free(f"{d}/{k}.cif"); print(d,k,r["form"],"dV %+.1f%%"%(100*r["dv"]),"strain xx yy zz",np.round(100*(np.diag(r["F"])-1),2),flush=True)
            except Exception as e: print(d,k,"ERR",type(e).__name__,str(e)[:120],flush=True)
