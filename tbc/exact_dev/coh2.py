import json,glob; from full import *
D="/home/user/DiscoveredMaterials/tbc/data/agf/"
def fj(n):
    j=json.load(open(D+n+".json")); f,X=np.array(j["f_THz"]),np.array(j["Xi"]); return np.interp(W/2/np.pi/1e12,np.r_[0,f],np.r_[0,X],right=0)/(2*np.pi*j["A"]*1e-20)
s4=open("score4.py").read(); i=s4.index('t="t2/pk/"'); j=s4.index("if __name__!="); exec(s4[i:j]); loc={f.split("/")[-1]:f for f,_,_ in R}
for n,p,ref in(("MgO100_Al100","t7/pk/MgO_Al","500"),("TiN100_MgO100",loc.get("TiN_MgO100"),"700"),("TiN100_MgO100","t7/pk/MgO_TiN","550"),("SiC3C100_TiN100","t7/pk/SiC_TiN","230"),("AlN0001_GaN0001",loc.get("AlN_GaN"),"320-490"),("GaN0001_SiC4H0001",loc.get("GaN_SiC"),"230-305"),("AlN0001_SiC4H0001",loc.get("AlN_SiC"),"470")):
    try:
        d=pickle.load(open(p+".pkl","rb")); c=[x for x in ep2.upd(d) if x is not None][0]; o=ep2.G(d,300,[c]); c.Mel=fj(n); print("%-19s measured %-8s entry2 %4.0f | exact %4.0f  +inel %4.0f  +corr %4.0f"%(n,ref,o,c.parts(300)[0]/1e6,curve(d,c,300,False),curve(d,c,300)),flush=True)
    except Exception as e: print(n,p,"ERR",type(e).__name__,e)
