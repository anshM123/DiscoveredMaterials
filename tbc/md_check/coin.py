"""rotated coincidence cells of fcc(111) metal on diamond(111): N_C diamond and N_M metal atoms per layer"""
import sys,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..'))
import numpy as np
from ase import Atoms
A0=dict(Al=4.05,Au=4.08,Pt=3.924,Pb=4.95,Cu=3.615,Ni=3.524); ACC=3.567
CELL={"Pt":((4,0),(3,1)),"Au":((4,0),(2,2)),"Al":((3,3),(4,1)),"Pb":((5,0),(3,1)),"Cu":((4,0),(4,0)),"Ni":((4,0),(4,0))}   # (h,k) of the common cell vector in each 1x1 lattice
def layer(d,hk,ang0):
    """points of a hexagonal lattice (spacing d) inside the cell whose vector is h a1 + k a2, rotated so that this vector lies along x"""
    a1=np.array([d,0.]); a2=np.array([d/2,d*np.sqrt(3)/2]); h,k=hk; v=h*a1+k*a2; L=np.linalg.norm(v); t=-np.arctan2(v[1],v[0]); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); return (R@a1,R@a2),L
def fill(a1,a2,L,shift):
    A=np.array([[L,0],[L/2,L*np.sqrt(3)/2]]); P=[]
    for i in range(-20,21):
        for j in range(-20,21):
            p=i*a1+j*a2+shift; f=np.linalg.solve(A.T,p); f=f-np.floor(f+1e-7); q=f@A
            if not any(np.linalg.norm(q-x)<1e-3 for x in P): P.append(q)
    return np.array(P)
def make(el,NB=5,NM=9,gap=2.1,termH=False):
    dc=ACC/np.sqrt(2); dm=A0[el]/np.sqrt(2); hc,hm=CELL[el]; (a1,a2),L=layer(dc,hc,0); (b1,b2),Lm=layer(dm,hm,0); e=L/Lm-1; b1,b2=b1*(1+e),b2*(1+e)
    pos=[];sy=[];z=0.; s=(a1+a2)/3
    # diamond(111) from below: bilayers, top atom has three bonds down
    for b in range(NB):
        for sh,dz in((b*s,0.),((b+1)*s,ACC*np.sqrt(3)/12)): P=fill(a1,a2,L,sh); pos+=[(x,y,z+dz) for x,y in P]; sy+=["C"]*len(P)
        z+=ACC*np.sqrt(3)/3
    zt=max(p[2] for p in pos); hM=A0[el]/np.sqrt(3)/(1+e); t=(b1+b2)/3
    for l in range(NM): P=fill(b1,b2,L,l*t); pos+=[(x,y,zt+gap+l*hM) for x,y in P]; sy+=[el]*len(P)
    a=Atoms(sy,positions=pos); a.positions[:,2]+=4; a.set_cell([[L,0,0],[L/2,L*np.sqrt(3)/2,0],[0,0,a.positions[:,2].max()+10]]); a.pbc=True; return a,e
if __name__=="__main__":
    from ase.neighborlist import neighbor_list
    for el in CELL:
        a,e=make(el); s=np.array(a.get_chemical_symbols()); i=neighbor_list("i",a,{("C","C"):1.7,(el,el):A0[el]/np.sqrt(2)*1.12}); n=np.bincount(i,minlength=len(a)); z=a.positions[:,2]
        print(el,len(a),"strain %.2f%%"%(100*e),"per layer",(s=="C").sum()//10,(s==el).sum()//9,"area %.1f"%np.linalg.norm(np.cross(a.cell[0],a.cell[1])),"C coord",np.bincount(n[s=="C"]),"M",np.bincount(n[s==el]))
