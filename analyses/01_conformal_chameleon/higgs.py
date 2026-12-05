from darkclock.paths import res as rpath
import numpy as np, json
v=246.22; mh=125.25; Mp=2.435e18; mN=0.9389; fN=0.30; me=0.000511; mu_=0.93149
lam=mh**2/(2*v**2); mu2=mh**2/2
VEW=mu2**2/(4*lam)
rhoL=(2.24e-12)**4
theta_grav=v/(fN*Mp)            # mixing angle for beta=1 (gravitational strength on nucleons)
def efrac(Z,A): return Z*me/(A*mu_)
dTiPt=efrac(22,47.867)-efrac(78,195.08)
dBE=(8.723-7.920)/931.5        # binding energy per nucleon fraction difference Ti vs Pt
eta_bound=2.3e-15*2            # ~2 sigma-ish
beta_max_e=np.sqrt(eta_bound/(2*(1-fN)*dTiPt))
beta_max_univ_cassini=np.sqrt(2.3e-5/2)
out=dict(lambda_h=lam, V_EW_GeV4=VEW, rho_Lambda_GeV4=rhoL, ratio=VEW/rhoL,
 theta_for_beta1=theta_grav, dTiPt_electron_frac=dTiPt, dBE_frac=dBE,
 beta_max_unscreened_EP_electrons=beta_max_e, beta_max_unscreened_cassini_universal=beta_max_univ_cassini,
 dlnv_max_methanol=3e-7/(1-fN))
print(json.dumps(out,indent=1))
json.dump(out,open(rpath('results_higgs.json'),'w'),indent=1)
