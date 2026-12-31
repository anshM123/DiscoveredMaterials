import numpy as np
def plane(z,sy):
    sy=np.array(sy); e1=set(sy[z<z.min()+3]); e2=set(sy[z>z.max()-3]); u1,u2=e1-e2,e2-e1
    a=z[np.isin(sy,list(u1))].max() if u1 else None; b=z[np.isin(sy,list(u2))].min() if u2 else None
    if a is None: return b-1.
    if b is None: return a+1.
    return .5*(a+b)
