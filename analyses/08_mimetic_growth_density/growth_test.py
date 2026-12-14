from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.growth import grow
from darkclock.constants import C, OMR
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236; H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json'))); rec=json.load(open(rpath('recon_mimetic.json'))); fm=json.load(open(rpath('fit_mimetic.json')))
RSD=[(0.15,0.53,0.16),(0.38,0.500,0.047),(0.51,0.455,0.039),(0.70,0.448,0.043),(0.85,0.315,0.095),(1.48,0.462,0.045)]  # eBOSS DR16 Table III, RSD seul
S8D={'KiDS-Legacy':(0.815,0.0185),'DES-Y3':(0.776,0.017)}
SIG8_REF=0.811   # Planck 2018 ΛCDM ; on normalise chaque modèle par le rapport de croissance à ΛCDM (même physique primordiale)
rb=ob/C**2*a**-3
def bg_std(h,omc,w0=-1,wa=0):
    H=like.H_w0wa(lna,h,omc,ob,w0,wa); return H, omc/C**2*a**-3, np.zeros_like(a)
def bg_mim(omc,vfun):
    H,E,V,T=H_mimetic(lna,omc,vfun,ob); dV=np.gradient(V,T); return H,E,dV
def analyse(H,eps,dV,omc,label):
    g=grow(lna,H,eps,rb,dV); return g
models={}
models['ΛCDM']=bg_std(*ref['lcdm']['x'])+(ref['lcdm']['x'][1],)
h,omc,w0,wa=ref['w0wa']['x']; models['w0wa (EN non couplée)']=bg_std(h,omc,w0,wa)+(omc,)
# reconstruction mimétique de w0wa
Hw=like.H_w0wa(lna,h,omc,ob,w0,wa); w=w0+wa*(1-a); ode=h**2-omc-ob-OMR
rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))/C**2; V=-w*rde
t=np.concatenate([[0],np.cumsum(0.5*(1/Hw[1:]+1/Hw[:-1])*(lna[1]-lna[0]))])+1/(2*Hw[0]); dVdt=np.gradient(V,t)
models['mimétique = DESI (w0wa)']=bg_mim(omc,lambda tt:(np.interp(tt,t,V),np.interp(tt,t,dVdt)))+(omc,)
x=rec['cos']['x']; models['mimétique cosinus']=bg_mim(x[0],lambda tt:(x[1]*H0R**2*(1+np.cos(tt/(x[2]*T0R)+x[3])), -x[1]*H0R**2*np.sin(tt/(x[2]*T0R)+x[3])/(x[2]*T0R)))+(x[0],)
Hc,_,_,_=models['mimétique cosinus']; models['jumeau non couplé du cosinus']=(Hc,x[0]/C**2*a**-3,np.zeros_like(a),x[0])   # même H(z), poussière conservée
x=fm['expo']['x']; models['mimétique exponentiel']=bg_mim(x[0],lambda tt:(x[1]*H0R**2*np.exp(-tt/(x[2]*T0R)), -x[1]*H0R**2*np.exp(-tt/(x[2]*T0R))/(x[2]*T0R)))+(x[0],)
out={}; gref=None; drho_ref=None
ZD=[0,0.3,0.5,1.0]
for name,(H,eps,dV,omc) in models.items():
    g=grow(lna,H,eps,rb,dV)
    if gref is None: gref=g
    s8=SIG8_REF*(g['dm0']/gref['dm0'])
    H0=H[-1]; Om=(eps[-1]+rb[-1])/H0**2; S8=s8*np.sqrt(Om/0.3)
    fs=lambda z: s8*(-np.interp(-np.log1p(z),g['lna'],g['Theta']))/g['dm0']
    chi_rsd=sum(((fs(z)-v)/e)**2 for z,v,e in RSD)
    chiS={k:((S8-v)/e)**2 for k,(v,e) in S8D.items()}
    o=like.observables(lna,H[:,None],ob,omc+ob); chibg=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    rc=1.878e-26*(H0*C)**2; mp=1.6726e-27
    dens=dict(h=float(H0*C),Om_b=float(rb[-1]/H0**2),Om_poussiere=float(eps[-1]/H0**2),Om_DE=float(1-Om-OMR/(H0*C)**2),Om_r=float(OMR/(H0*C)**2),
              rho_crit_kg_m3=float(rc),protons_par_m3=float(rc/mp),Om_poussiere_sur_standard=float(eps[-1]/(omc/C**2)))
    # contraste de densité absolu δρ = ε δ_c + ρ_b δ_b (ce que voient les lentilles), même normalisation primordiale
    m=lna>=g['lna'][0]
    drho=g['dm']*(eps[m]+rb[m]); drz={str(z):float(np.interp(-np.log1p(z),g['lna'],drho)) for z in ZD}
    if drho_ref is None: drho_ref=drz
    ratio={k:drz[k]/drho_ref[k] for k in drz}
    out_ratio=ratio
    out[name]=dict(ratio_drho_vs_LCDM=out_ratio,chi2_fond=chibg,sigma8=float(s8),S8=float(S8),Om=float(Om),fs8={str(z):float(fs(z)) for z,_,_ in RSD},chi2_rsd=float(chi_rsd),chi2_S8=chiS,densites=dens)
    print(f"{name:28s} fond {chibg:8.2f}  σ8 {s8:.3f}  Ωm {Om:.3f}  S8 {S8:.3f}  χ²RSD {chi_rsd:5.2f}  χ²KiDS {chiS['KiDS-Legacy']:5.2f}  χ²DES {chiS['DES-Y3']:5.2f}  fσ8(0.38,0.51,0.70)=",[round(fs(z),3) for z in [0.38,0.51,0.70]])
    print('    densités',{k:round(v,4) if v<1e3 else '%.3e'%v for k,v in dens.items()})
# écarts relatifs maximaux de fσ8 aux six redshifts RSD, et contraste absolu δρ, pour les paires à comparer
def ecarts(A,B):
    fa,fb=out[A]['fs8'],out[B]['fs8']; ra,rb_=out[A]['ratio_drho_vs_LCDM'],out[B]['ratio_drho_vs_LCDM']
    return dict(fs8_max=float(max(abs(fa[k]/fb[k]-1) for k in fa)),drho={k:float(ra[k]/rb_[k]-1) for k in ra})
paires={'reconstruction / w0wa':('mimétique = DESI (w0wa)','w0wa (EN non couplée)'),'reconstruction / ΛCDM':('mimétique = DESI (w0wa)','ΛCDM'),
        'w0wa / ΛCDM':('w0wa (EN non couplée)','ΛCDM'),'cosinus / jumeau':('mimétique cosinus','jumeau non couplé du cosinus'),
        'cosinus / ΛCDM':('mimétique cosinus','ΛCDM'),'cosinus / w0wa':('mimétique cosinus','w0wa (EN non couplée)')}
out['ecarts']={k:ecarts(*v) for k,v in paires.items()}
for k,v in out['ecarts'].items(): print(f"{k:24s} max|Δfσ8| = {100*v['fs8_max']:.2f} %   δρ : "+', '.join(f"z={z} {100*d:+.2f} %" for z,d in v['drho'].items()))
json.dump(out,open(rpath('growth_test.json'),'w'),indent=1)
