"""
generate_forecasts_hybrid_fix_lowT_seeded.py
=============================================
Paired forecast for: train_models_hybrid_fix_lowT_seeded.py
RESULTS_DIR: Results_Hybrid_CVAE_Fix_LowT_seed42

Key design choices (consistent with training):
  - HybridCVAE class with param_dim read from checkpoint
  - PhysicsParameterSampler (Edwards/LARMIP-2) — NO γ upper cap (matches training)
  - Seed = 42 for reproducible physics sampling
  - CESM 6.0 + 8.5 included
  - 150 samples × 3 models per scenario
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json, warnings, os, pickle, random
warnings.filterwarnings('ignore')

try:
    from mat4py import loadmat
except ImportError:
    from scipy.io import loadmat


# ============================================================
# CONFIGURATION
# ============================================================
SEED        = 42
RESULTS_DIR = f'Results_Hybrid_CVAE_Final_paper'

print(f"\n{'='*65}")
print(f"Forecast: Hybrid CVAE Fix + LowT Glaciers (seed={SEED})")
print(f"Results:  {RESULTS_DIR}/")
print(f"{'='*65}\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
print(f"Random seed fixed → {SEED}")

LIMITED_YAXIS_REGIONS = {'AIS','GIS','WAIS','EAIS','Peninsula'}
SCENARIO_COLORS = {
    'SSP1-1.9':'#2ca02c','SSP1-2.6':'#1f77b4','SSP2-4.5':'#ff7f0e',
    'SSP3-7.0':'#d62728','SSP5-8.5':'#8b0000','NDC':'#9467bd',
    'CESM6.0':'#17becf','CESM8.5':'#e377c2',
}
REGION_NAMES = {
    'GIS':'Greenland Ice Sheet','AIS':'Antarctic Ice Sheet (Total)',
    'WAIS':'West Antarctic Ice Sheet','EAIS':'East Antarctic Ice Sheet',
    'Peninsula':'Antarctic Peninsula',
}
for i in range(1,20): REGION_NAMES[f'GLACIERS-{i}'] = f'Glacier Region {i}'


def configure_matplotlib():
    plt.rcParams.update({
        'font.size':16,'axes.labelsize':18,'axes.titlesize':20,
        'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14,
        'figure.titlesize':22,'lines.linewidth':1.5,'savefig.dpi':300,
        'savefig.bbox':'tight','figure.facecolor':'white','axes.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':0.25,'grid.linewidth':0.6,'font.family':'sans-serif',
        'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    })
configure_matplotlib()


# ============================================================
# PHYSICS PARAMETER SAMPLER  (identical to training — no γ upper cap)
# ============================================================
class PhysicsParameterSampler:
    _KAPPA_MU_LOG=np.log(0.62); _KAPPA_SIGMA_LOG=0.51; _KAPPA_MIN=0.05; _KAPPA_MAX=3.0
    _GAMMA_MU_LOG=0.0;          _GAMMA_SIGMA_LOG=1.25; _GAMMA_MIN=0.01
    # NO upper cap on γ — consistent with training (doc1/hybrid_fix_lowT)

    def sample_kappa(self,n,risk_averse=False):
        mu=self._KAPPA_MU_LOG+(self._KAPPA_SIGMA_LOG if risk_averse else 0.0)
        return np.clip(np.random.lognormal(mu,self._KAPPA_SIGMA_LOG,n),self._KAPPA_MIN,self._KAPPA_MAX)

    def sample_gamma(self,n,risk_averse=False):
        mu=self._GAMMA_MU_LOG+(self._GAMMA_SIGMA_LOG if risk_averse else 0.0)
        return np.maximum(np.random.lognormal(mu,self._GAMMA_SIGMA_LOG,n),self._GAMMA_MIN)

    def sample_collapse(self,n,risk_averse=False):
        return np.random.uniform(0.30 if risk_averse else 0.00, 1.00 if risk_averse else 0.50, n)

    def sample_params_tensor(self,region_name,n):
        if 'GIS' in region_name:
            return torch.FloatTensor(self.sample_kappa(n)).unsqueeze(1).to(device)
        elif region_name in ['AIS','WAIS','EAIS','Peninsula']:
            return torch.FloatTensor(np.column_stack([self.sample_gamma(n),self.sample_collapse(n)])).to(device)
        return None

_SAMPLER = PhysicsParameterSampler()


# ============================================================
# HYBRID CVAE MODEL  (param_dim from checkpoint)
# ============================================================
class HybridCVAE(nn.Module):
    def __init__(self, region_name, temp_dim=86, slr_dim=86,
                 latent_dim=64, hidden_dim=512, param_dim=None):
        super().__init__()
        self.region_name=region_name; self.latent_dim=latent_dim; self.hidden_dim=hidden_dim
        if param_dim is not None:        self.param_dim=param_dim
        elif 'GIS' in region_name:       self.param_dim=1
        elif region_name in ['AIS','WAIS','EAIS','Peninsula']: self.param_dim=2
        else:                             self.param_dim=0
        H=hidden_dim; ei=temp_dim+slr_dim+self.param_dim; di=latent_dim+temp_dim+self.param_dim
        self.encoder=nn.Sequential(
            nn.Linear(ei,H),nn.LayerNorm(H),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(H,H),nn.LayerNorm(H),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(H,H//2),nn.LayerNorm(H//2),nn.ReLU(),nn.Dropout(0.1))
        self.mu_layer=nn.Linear(H//2,latent_dim); self.logvar_layer=nn.Linear(H//2,latent_dim)
        self.decoder=nn.Sequential(
            nn.Linear(di,H//2),nn.LayerNorm(H//2),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(H//2,H),nn.LayerNorm(H),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(H,H),nn.LayerNorm(H),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(H,slr_dim))

    def decode(self,z,temperature,params=None):
        x=(torch.cat([z,temperature,params],dim=-1) if self.param_dim>0 and params is not None
           else torch.cat([z,temperature],dim=-1))
        out=self.decoder(x).clone(); out[:,0]=0.0; return out

    def generate(self,temperature,n_samples=100,uncertainty_multiplier=1.0):
        B=temperature.shape[0]
        z=torch.randn(n_samples,B,self.latent_dim,device=temperature.device)*uncertainty_multiplier
        Te=temperature.unsqueeze(0).repeat(n_samples,1,1)
        uf={'WAIS':1.8,'Peninsula':1.5,'AIS':1.5,'EAIS':1.3,'GIS':1.2}.get(self.region_name,1.0)
        gen=[]
        for i in range(n_samples):
            params=_SAMPLER.sample_params_tensor(self.region_name,B)
            s=self.decode(z[i],Te[i],params)
            n=torch.randn_like(s)*0.1*uf*uncertainty_multiplier
            n[:,0]=0.0; s=(s+n).clone(); s[:,0]=0.0; gen.append(s)
        return torch.stack(gen,dim=0)


# ============================================================
# UTILITIES
# ============================================================
def enforce_zero_start(arr):
    if arr.ndim==2:
        arr=arr-arr[:,0:1]
        for i in range(arr.shape[0]): arr[i]=np.maximum.accumulate(arr[i])
    elif arr.ndim==3:
        arr=arr-arr[:,:,0:1]
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]): arr[i,j]=np.maximum.accumulate(arr[i,j])
    return arr

def load_training_slr(region_name,bp=''):
    try:
        if region_name=='WAIS': return np.load(f'{bp}wais_models_86.npy')
        elif region_name=='EAIS': return np.load(f'{bp}eais_models_86.npy')
        elif region_name=='Peninsula': return np.load(f'{bp}peninsula_models_86.npy')
        elif region_name=='AIS': return np.array(loadmat(f'{bp}GHUB-AIS-WRITE-SLR.mat')['slr_samples'])
        elif region_name=='GIS': return np.array(loadmat(f'{bp}GHUB-GIS-WRITE-SLR.mat')['slr_samples'])
        else:
            n=region_name.split('-')[1]
            return np.array(loadmat(f'{bp}GHUB-GLACIERS-WRITE-SLR-{n}.mat')['slr_samples'])
    except Exception as e: print(f"  ⚠️ SLR {region_name}: {e}"); return np.zeros((100,86))

def load_training_temp(region_name,bp=''):
    try:
        if region_name in ['WAIS','EAIS','Peninsula','AIS']:
            return np.array(loadmat(f'{bp}GHUB-AIS-WRITE-TEMP.mat')['temp_samples'])
        elif region_name=='GIS':
            return np.array(loadmat(f'{bp}GHUB-GIS-WRITE-TEMP.mat')['temp_samples'])
        else:
            n=region_name.split('-')[1]
            return np.array(loadmat(f'{bp}GHUB-GLACIERS-WRITE-TEMP-{n}.mat')['temp_samples'])
    except Exception as e: print(f"  ⚠️ Temp {region_name}: {e}"); return np.zeros((100,86))

def load_models_and_scalers(region_name):
    rdir=os.path.join(RESULTS_DIR,region_name)
    with open(os.path.join(rdir,'scalers.pkl'),'rb') as f: scalers=pickle.load(f)
    ensemble=[]; i=0
    while True:
        path=os.path.join(rdir,f'model_ensemble_{i}.pkl')
        if not os.path.exists(path): break
        ck=torch.load(path,map_location=device,weights_only=False)
        m=HybridCVAE(ck['region_name'],latent_dim=ck['latent_dim'],
                      hidden_dim=ck['hidden_dim'],param_dim=ck.get('param_dim')).to(device)
        m.load_state_dict(ck['model_state_dict']); m.eval(); ensemble.append(m); i+=1
    print(f"  Loaded {len(ensemble)} Hybrid models for {region_name}")
    if not ensemble: raise RuntimeError(f"No models in {rdir}")
    return ensemble, scalers

def generate_forecasts(region_name,ensemble,scalers,scenario_data,n_samples=150):
    tn=scalers['temp_scaler'].transform(scenario_data)
    tt=torch.FloatTensor(tn).to(device)
    all_s=[]
    for model in ensemble:
        with torch.no_grad():
            sn=model.generate(tt,n_samples,uncertainty_multiplier=1.2).cpu().numpy()
            for i in range(n_samples): all_s.append(scalers['slr_scaler'].inverse_transform(sn[i]))
    combined=enforce_zero_start(np.array(all_s))
    return {
        'mean':np.mean(combined,axis=0),'std':np.std(combined,axis=0),
        'q05':np.percentile(combined,5,axis=0),'q10':np.percentile(combined,10,axis=0),
        'q17':np.percentile(combined,17,axis=0),'q25':np.percentile(combined,25,axis=0),
        'q50':np.percentile(combined,50,axis=0),'q75':np.percentile(combined,75,axis=0),
        'q83':np.percentile(combined,83,axis=0),'q90':np.percentile(combined,90,axis=0),
        'q95':np.percentile(combined,95,axis=0),'samples':combined,
    }

def generate_single_prediction(region_name,ensemble,scalers,temp_single,n_samples=80):
    tn=scalers['temp_scaler'].transform(temp_single[np.newaxis,:]); tt=torch.FloatTensor(tn).to(device)
    all_s=[]
    for model in ensemble:
        with torch.no_grad():
            sn=model.generate(tt,n_samples,uncertainty_multiplier=1.2).cpu().numpy()
            for i in range(n_samples): all_s.append(scalers['slr_scaler'].inverse_transform(sn[i])[0])
    combined=np.array(all_s); return combined-combined[:,0:1]

def save_projections(region_name,forecasts,rdir,suffix):
    for yr,idx in [('2050',35),('2100',85)]:
        proj={}
        for scen,fc in forecasts.items():
            s=fc['samples']; vals=s[:,:,idx].flatten() if s.ndim==3 else s[:,idx].flatten()
            proj[scen]={'p05':float(np.percentile(vals,5)),'p17':float(np.percentile(vals,17)),
                         'p25':float(np.percentile(vals,25)),'p50':float(np.percentile(vals,50)),
                         'p75':float(np.percentile(vals,75)),'p83':float(np.percentile(vals,83)),
                         'p95':float(np.percentile(vals,95)),'mean':float(np.mean(vals)),
                         'std':float(np.std(vals)),'samples':vals}
        with open(os.path.join(rdir,f'projections_{yr}_{suffix}.pkl'),'wb') as f: pickle.dump(proj,f)
        jp={k:{kk:vv for kk,vv in v.items() if kk!='samples'} for k,v in proj.items()}
        with open(os.path.join(rdir,f'projections_{yr}_{suffix}.json'),'w') as f: json.dump(jp,f,indent=2)
    print(f"  ✅ {suffix} projections saved for {region_name}")


# ============================================================
# FIGURES
# ============================================================
def plot_training_vs_scenarios(region_name,ensemble,scalers,tr_temp,tr_slr,
                                scen119,scen585,years,save_path):
    display=REGION_NAMES.get(region_name,region_name)
    rng=np.random.default_rng(2024)
    t119=scen119[int(rng.integers(0,len(scen119)))]; t585=scen585[int(rng.integers(0,len(scen585)))]
    s119=generate_single_prediction(region_name,ensemble,scalers,t119)
    s585=generate_single_prediction(region_name,ensemble,scalers,t585)
    pcts=lambda a:(np.percentile(a,5,axis=0),np.percentile(a,50,axis=0),np.percentile(a,95,axis=0))
    q05_119,q50_119,q95_119=pcts(s119); q05_585,q50_585,q95_585=pcts(s585)
    fig=plt.figure(figsize=(16,6)); gs=gridspec.GridSpec(1,2,figure=fig,wspace=0.32)
    ax1=fig.add_subplot(gs[0]); ax2=fig.add_subplot(gs[1])
    for i in range(len(tr_temp)): ax1.plot(years,tr_temp[i],color='#333',alpha=0.4,lw=0.8)
    ax1.plot([],[],color='#333',alpha=0.8,lw=1.5,label=f'Training (n={len(tr_temp)})')
    ax1.plot(years,t119,color='#e3170a',lw=2.5,label='SSP1-1.9 (sample)',zorder=5)
    ax1.plot(years,t585,color='#f5a623',lw=2.5,label='SSP5-8.5 (sample)',zorder=5)
    ax1.set_xlim(2015,2100); ax1.set(xlabel='Year',ylabel='Temperature Anomaly (°C)',title='Input Temperature')
    ax1.legend(fontsize=13,framealpha=0.8); ax1.tick_params(labelsize=15)
    ax1.text(0.04,0.97,'a',transform=ax1.transAxes,fontsize=22,fontweight='bold',va='top')
    for i in range(len(tr_slr)): ax2.plot(years,tr_slr[i],color='#333',alpha=0.3,lw=0.8)
    ax2.fill_between(years,q05_119,q95_119,color='#e3170a',alpha=0.18)
    ax2.plot(years,q50_119,color='#e3170a',lw=2.5,label='SSP1-1.9 (median ± 90% CI)',zorder=5)
    ax2.fill_between(years,q05_585,q95_585,color='#f5a623',alpha=0.18)
    ax2.plot(years,q50_585,color='#f5a623',lw=2.5,label='SSP5-8.5 (median ± 90% CI)',zorder=5)
    ax2.set_xlim(2015,2100); ax2.set(xlabel='Year',ylabel='Sea Level Rise (cm)',title='Hybrid CVAE SLR')
    ax2.legend(fontsize=12,framealpha=0.8); ax2.tick_params(labelsize=15)
    ax2.text(0.04,0.97,'b',transform=ax2.transAxes,fontsize=22,fontweight='bold',va='top')
    if region_name in LIMITED_YAXIS_REGIONS: ax2.set_ylim(-1,10)
    fig.suptitle(f'{display} — Training Data vs Scenario Predictions (Hybrid CVAE)',fontsize=22,fontweight='bold',y=1.02)
    plt.savefig(save_path,dpi=300,bbox_inches='tight'); plt.close(fig); print(f"  📊 {save_path}")

def plot_fair_scenarios(region_name,forecasts,tr_slr,years,save_path):
    fig,ax=plt.subplots(figsize=(12,8))
    n=min(300,len(tr_slr))
    for i in range(n): ax.plot(years,tr_slr[i],color='black',alpha=0.5,lw=0.5)
    ax.plot([],[],color='black',alpha=0.5,lw=1.0,label='Training Data')
    for scen in ['NDC','SSP1-1.9','SSP1-2.6','SSP2-4.5','SSP3-7.0','SSP5-8.5']:
        if scen not in forecasts: continue
        fc=forecasts[scen]; color=SCENARIO_COLORS.get(scen,'#333')
        q05=fc['q05'].mean(0) if fc['q05'].ndim>1 else fc['q05']
        q50=fc['q50'].mean(0) if fc['q50'].ndim>1 else fc['q50']
        q95=fc['q95'].mean(0) if fc['q95'].ndim>1 else fc['q95']
        ax.fill_between(years,q05,q95,alpha=0.20,color=color)
        ax.plot(years,q50,color=color,lw=2.5,label=scen,marker='o',markersize=3,markevery=10)
    ax.set_xlim(2015,2100); ax.set(xlabel='Year',ylabel='SLR (cm)',
        title=f'{REGION_NAMES.get(region_name,region_name)}\n(Hybrid CVAE — Explicit κ/γ/C)')
    ax.legend(loc='upper left',fontsize=10,ncol=2); ax.grid(True,alpha=0.3)
    if region_name in LIMITED_YAXIS_REGIONS: ax.set_ylim(-1,10)
    plt.tight_layout(); plt.savefig(save_path,dpi=300,bbox_inches='tight'); plt.close()
    print(f"  📊 {save_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n"+"="*70)
    print("HYBRID CVAE FORECAST — Fix + LowT Glaciers (seeded)")
    print(f"  RESULTS_DIR: {RESULTS_DIR}")
    print(f"  PhysicsParameterSampler: Edwards/LARMIP-2 (no γ upper cap — matches training)")
    print(f"  CESM 6.0 and 8.5: INCLUDED")
    print("="*70+"\n")

    regions=['AIS','GIS']+[f'GLACIERS-{i}' for i in range(1,20)]+['WAIS','EAIS','Peninsula']
    years=np.linspace(2015,2100,86)

    print("Loading FAIR scenario files...")
    fair_files={'SSP1-1.9':'temp119.npy','SSP1-2.6':'temp126.npy','SSP2-4.5':'temp245.npy',
                'SSP3-7.0':'temp370.npy','SSP5-8.5':'temp585.npy','NDC':'tempNDC.npy'}
    fair={}
    for name,fname in fair_files.items():
        try: fair[name]=np.load(fname); print(f"  ✅ {name}: {fair[name].shape}")
        except Exception as e: print(f"  ⚠️ {fname}: {e}")
    if not fair: print("❌ No FAIR files."); return

    print("\nLoading CESM scenario files...")
    cesm={}
    for name,fname in [('CESM6.0','CESM_6.0.mat'),('CESM8.5','CESM_8.5.mat')]:
        try:
            arr=np.array(loadmat(fname)['temp_samples'])
            if arr.ndim==2 and arr.shape[0]==86 and arr.shape[1]!=86: arr=arr.T
            cesm[name]=arr; print(f"  ✅ {name}: {arr.shape}")
        except Exception as e: print(f"  ⚠️ {fname}: {e}")

    for region in regions:
        print(f"\n{'='*65}\n{REGION_NAMES.get(region,region)}\n{'='*65}")
        rdir=os.path.join(RESULTS_DIR,region)
        if not os.path.exists(rdir): print(f"  ⚠️ Skipping — {rdir} not found"); continue
        try:
            ensemble,scalers=load_models_and_scalers(region)
            tr_slr=load_training_slr(region); tr_temp=load_training_temp(region)
            if 'SSP1-1.9' in fair and 'SSP5-8.5' in fair:
                plot_training_vs_scenarios(region,ensemble,scalers,tr_temp,tr_slr,
                    fair['SSP1-1.9'],fair['SSP5-8.5'],years,
                    os.path.join(rdir,f'training_vs_scenarios_{region}.png'))
            print("  Generating FAIR forecasts...")
            fair_fc={}
            for scen,data in fair.items():
                print(f"    {scen} (n={data.shape[0]})...")
                fair_fc[scen]=generate_forecasts(region,ensemble,scalers,data)
            plot_fair_scenarios(region,fair_fc,tr_slr,years,
                                os.path.join(rdir,f'FAIR_scenarios_{region}.png'))
            with open(os.path.join(rdir,'fair_forecasts.pkl'),'wb') as f: pickle.dump(fair_fc,f)
            print(f"  ✅ fair_forecasts.pkl"); save_projections(region,fair_fc,rdir,'FAIR')
            if cesm:
                print("  Generating CESM forecasts...")
                cesm_fc={}
                for cname,cdata in cesm.items():
                    print(f"    {cname} (n={cdata.shape[0]})...")
                    cesm_fc[cname]=generate_forecasts(region,ensemble,scalers,cdata)
                with open(os.path.join(rdir,'cesm_forecasts.pkl'),'wb') as f: pickle.dump(cesm_fc,f)
                save_projections(region,cesm_fc,rdir,'CESM')
            print(f"  ✅ Completed {region}")
        except Exception as e:
            print(f"  ❌ {region}: {e}"); import traceback; traceback.print_exc()

    print("\n"+"="*70)
    print(f"✅ DONE — Hybrid CVAE Fix + LowT Glaciers (seed={SEED})")
    print(f"Results: {RESULTS_DIR}/")
    print("="*70+"\n")

if __name__=="__main__": main()