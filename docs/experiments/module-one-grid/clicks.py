"""opening + middle of a track with a click on each beat and a higher one on the "1": clip(y, grid, out, shift=0)"""
import numpy as np, soundfile as sf
def clip(y,g,out,shift=0,n=14):
    SR=22050; ib=60/g['bpm']; dur=len(y)/SR; first=g['first']+shift*ib; k0=int(np.ceil(-first/ib)); z=.6*y/np.abs(y).max()
    for k in range(k0,int((dur-first)/ib)):
        i=int((first+k*ib)*SR); one=k%4==0; m=int(.05*SR); t=np.arange(m)/SR
        if 0<=i<len(z)-m: z[i:i+m]+=(.6 if one else .3)*np.sin(2*np.pi*(2400 if one else 1100)*t)*np.exp(-t/.012)
    j=int((first+4*ib*round((dur*.45-first)/(4*ib)))*SR)-2205
    sf.write(out,np.clip(np.concatenate([z[:n*SR],np.zeros(SR),z[j:j+n*SR]]),-1,1),SR)
