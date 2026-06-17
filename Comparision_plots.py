"""
generate_comparison_pdfs.py
============================
Generates 8 publication-quality figures + summary txt tables.

"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde, norm
import pickle
import os
import json
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# CONFIGURATION
# =============================================================================

SEED       = 42
PURE_DIR   = f'Results_Pure_CVAE_Fix_LowT_seed{SEED}'
HYBRID_DIR = f'Results_Hybrid_CVAE_Fix_LowT_seed{SEED}'
OUTPUT_DIR = f'Comparision__CVAE_Fix_LowT_seed{SEED}'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# IPCC AR6 MEDIAN VALUES (2100 only, cm SLE)
# Source: IPCC AR6 WG1 Table 9.9 / Fig 9.26
# =============================================================================

IPCC_2100_MEDIANS = {
    'GIS':              {'SSP1-1.9':  4.5, 'SSP5-8.5': 13.0},
    'ANTARCTICA_TOTAL': {'SSP1-1.9': 10.3, 'SSP5-8.5': 11.5},
    'GLACIERS_TOTAL':   {'SSP1-1.9':  7.7, 'SSP5-8.5': 17.8},
    'LAND_ICE_TOTAL':   {'SSP1-1.9': 22.5, 'SSP5-8.5': 42.3},
}

# =============================================================================
# MATPLOTLIB — NATURE FIGURE QUALITY
# =============================================================================

plt.rcParams.update({
    'font.size':         16,
    'axes.labelsize':    18,
    'axes.titlesize':    19,
    'xtick.labelsize':   15,
    'ytick.labelsize':   15,
    'legend.fontsize':   13,
    'figure.titlesize':  21,
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    'axes.linewidth':     1.4,
    'lines.linewidth':    2.5,
    'savefig.dpi':        300,
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':          True,
    'grid.alpha':         0.22,
    'grid.linestyle':    '--',
    'grid.linewidth':     0.6,
})

SCENARIO_COLORS = {
    'SSP1-1.9': '#2E8B57',
    'SSP1-2.6': '#4682B4',
    'SSP2-4.5': '#FF8C00',
    'SSP3-7.0': '#DC143C',
    'SSP5-8.5': '#8B0000',
    'NDC':      '#9370DB',
    'CESM6.0':  '#17becf',
    'CESM8.5':  '#e377c2',
}

SCENARIO_ORDER  = ['SSP1-1.9', 'NDC', 'SSP5-8.5']
ALL_SCENARIOS   = ['SSP1-1.9', 'SSP1-2.6', 'SSP2-4.5', 'SSP3-7.0',
                   'SSP5-8.5', 'NDC', 'CESM6.0', 'CESM8.5']
FOCUS_SCENARIOS = ['SSP1-1.9', 'NDC', 'SSP5-8.5']
FOCUS_REGIONS   = [
    ('GIS',   'Greenland Ice Sheet'),
    ('AIS',   'Antarctic Ice Sheet'),
    ('WAIS',  'West Antarctica'),
]

PANELS = [
    ('GIS',              'Greenland',             'a', 0, 0),
    ('ANTARCTICA_TOTAL', 'Antarctica',            'b', 0, 1),
    ('WAIS',             'West Antarctica',       'c', 0, 2),
    ('GLACIERS_TOTAL',   'Glaciers',              'd', 1, 0),
    ('GLACIERS-3',       'Arctic Canada (North)', 'e', 1, 1),
    ('LAND_ICE_TOTAL',   'Total Land Ice',        'f', 1, 2),
]

# Fig 3 — 3 panels: Peninsula | WAIS | Total Land Ice
FIG3_PANELS = [
    ('Peninsula',      'Peninsula',       'a', 0),
    ('WAIS',           'West Antarctica', 'b', 1),
    ('LAND_ICE_TOTAL', 'Total Land Ice',  'c', 2),
]
FIG3_XMIN = {
    'Peninsula':      -1,
    'WAIS':           -2,
    'LAND_ICE_TOTAL':  None,
}

PANEL_XLIMS_2100 = {
    'GIS':              (-5,  30),
    'ANTARCTICA_TOTAL': (-20, 25),
    'WAIS':             (-10, 15),
    'GLACIERS_TOTAL':   (-1,  35),
    'GLACIERS-3':       (-1,   5),
    'LAND_ICE_TOTAL':   (-5,  60),
}
PANEL_XLIMS_2050 = {
    'GIS':              (-2,  10),
    'ANTARCTICA_TOTAL': (-5,  10),
    'WAIS':             (-3,   6),
    'GLACIERS_TOTAL':   (-1,  12),
    'GLACIERS-3':       (-0.5, 2),
    'LAND_ICE_TOTAL':   (-2,  20),
}

# =============================================================================
# EDWARDS ET AL. 2021
# =============================================================================

EDWARDS_2100 = {
    'SSP1-1.9': {
        'GIS':(-6,2,11),'GLACIERS-3':(0.3,0.6,1.0),'GLACIERS_TOTAL':(4,7,10),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-3.0,0.0,3.0),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(0,13,28),
    },
    'SSP1-2.6': {
        'GIS':(-4,3,12),'GLACIERS-3':(0.4,0.8,1.3),'GLACIERS_TOTAL':(5,8,12),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-3.0,0.1,3.2),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(3,16,30),
    },
    'SSP2-4.5': {
        'GIS':(-2,5,14),'GLACIERS-3':(0.6,1.1,1.8),'GLACIERS_TOTAL':(7,11,15),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-2.9,0.3,3.7),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(7,20,35),
    },
    'SSP3-7.0': {
        'GIS':(0,8,17),'GLACIERS-3':(0.8,1.5,2.4),'GLACIERS_TOTAL':(10,14,19),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-2.8,0.5,4.5),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(13,27,41),
    },
    'SSP5-8.5': {
        'GIS':(2,10,20),'GLACIERS-3':(1.0,1.9,3.1),'GLACIERS_TOTAL':(12,16,21),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-2.6,0.8,5.8),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(16,30,46),
    },
    'NDC': {
        'GIS':(0,7,16),'GLACIERS-3':(0.7,1.3,2.1),'GLACIERS_TOTAL':(9,13,18),
        'WAIS':(-4,1,9),'AIS':(-5,4,14),'EAIS':(-2.9,0.4,4.0),
        'ANTARCTICA_TOTAL':(-5,4,14),'LAND_ICE_TOTAL':(11,25,40),
    },
}

EDWARDS_2050 = {
    'SSP1-1.9': {
        'GIS':(0.50,1.20,2.20),'GLACIERS-3':(0.10,0.30,0.50),
        'GLACIERS_TOTAL':(1.50,2.80,4.40),'WAIS':(-0.50,0.50,2.00),
        'AIS':(-1.80,0.60,3.80),'EAIS':(-1.50,0.00,1.50),
        'ANTARCTICA_TOTAL':(-1.80,0.60,3.80),'LAND_ICE_TOTAL':(0.20,4.60,10.40),
    },
    'SSP1-2.6': {
        'GIS':(0.60,1.40,2.60),'GLACIERS-3':(0.15,0.35,0.60),
        'GLACIERS_TOTAL':(1.80,3.20,5.00),'WAIS':(-0.50,0.60,2.10),
        'AIS':(-1.70,0.70,4.00),'EAIS':(-1.50,0.00,1.60),
        'ANTARCTICA_TOTAL':(-1.70,0.70,4.00),'LAND_ICE_TOTAL':(0.70,5.30,11.60),
    },
    'SSP2-4.5': {
        'GIS':(0.90,1.90,3.50),'GLACIERS-3':(0.20,0.45,0.75),
        'GLACIERS_TOTAL':(2.30,4.00,6.20),'WAIS':(-0.40,0.70,2.30),
        'AIS':(-1.50,0.90,4.50),'EAIS':(-1.40,0.10,1.80),
        'ANTARCTICA_TOTAL':(-1.50,0.90,4.50),'LAND_ICE_TOTAL':(1.70,6.80,14.20),
    },
    'SSP3-7.0': {
        'GIS':(1.20,2.50,4.60),'GLACIERS-3':(0.25,0.55,0.90),
        'GLACIERS_TOTAL':(2.80,4.80,7.40),'WAIS':(-0.40,0.80,2.60),
        'AIS':(-1.40,1.00,5.00),'EAIS':(-1.40,0.10,2.00),
        'ANTARCTICA_TOTAL':(-1.40,1.00,5.00),'LAND_ICE_TOTAL':(2.60,8.30,17.00),
    },
    'SSP5-8.5': {
        'GIS':(1.50,3.10,5.70),'GLACIERS-3':(0.30,0.65,1.05),
        'GLACIERS_TOTAL':(3.30,5.70,8.70),'WAIS':(-0.30,0.90,3.00),
        'AIS':(-1.20,1.20,5.80),'EAIS':(-1.30,0.20,2.30),
        'ANTARCTICA_TOTAL':(-1.20,1.20,5.80),'LAND_ICE_TOTAL':(3.60,10.00,20.20),
    },
    'NDC': {
        'GIS':(1.10,2.20,4.00),'GLACIERS-3':(0.22,0.50,0.82),
        'GLACIERS_TOTAL':(2.60,4.40,6.80),'WAIS':(-0.40,0.75,2.40),
        'AIS':(-1.45,0.95,4.70),'EAIS':(-1.40,0.10,1.90),
        'ANTARCTICA_TOTAL':(-1.45,0.95,4.70),'LAND_ICE_TOTAL':(2.25,7.55,15.50),
    },
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_projections(results_dir, year):
    regions = (
        ['AIS', 'GIS'] +
        [f'GLACIERS-{i}' for i in range(1, 20)] +
        ['WAIS', 'EAIS', 'Peninsula']
    )
    def _load_file(fpath, mode):
        if mode == 'pkl':
            with open(fpath, 'rb') as f: return pickle.load(f)
        with open(fpath, 'r') as f: return json.load(f)

    all_proj = {}
    for region in regions:
        region_data = {}
        for ext, mode in [('.pkl','pkl'),('.json','json')]:
            fpath = os.path.join(results_dir, region, f'projections_{year}_FAIR{ext}')
            if os.path.exists(fpath):
                try: region_data.update(_load_file(fpath,mode)); break
                except Exception as e: print(f"    Warning: {fpath}: {e}")
        for ext, mode in [('.pkl','pkl'),('.json','json')]:
            fpath = os.path.join(results_dir, region, f'projections_{year}_CESM{ext}')
            if os.path.exists(fpath):
                try: region_data.update(_load_file(fpath,mode)); break
                except Exception as e: print(f"    Warning: {fpath}: {e}")
        if region_data:
            all_proj[region] = region_data

    n = max(len(all_proj),1)
    nf = sum(1 for r in all_proj.values() for k in r if not k.startswith('CESM'))
    nc = sum(1 for r in all_proj.values() for k in r if k.startswith('CESM'))
    print(f"    Loaded {len(all_proj)} regions from {results_dir} "
          f"({nf//n} FAIR + {nc//n} CESM per region)")
    return all_proj


def _reconstruct_from_percentiles(d, n=2000):
    if not isinstance(d, dict): return None
    p05=d.get('p05') or d.get('p5'); p17=d.get('p17'); p25=d.get('p25')
    p50=d.get('p50') or d.get('median')
    p75=d.get('p75'); p83=d.get('p83'); p95=d.get('p95')
    if p50 is None: return None
    if p17 is None and p05 is not None: p17=p05+(p50-p05)*0.40
    if p83 is None and p95 is not None: p83=p50+(p95-p50)*0.60
    if p25 is None and p17 is not None: p25=p17+(p50-p17)*0.40
    if p75 is None and p83 is not None: p75=p50+(p83-p50)*0.60
    samples=[]
    for lo,hi,frac in [(p05,p17,0.12),(p17,p25,0.08),(p25,p50,0.25),
                       (p50,p75,0.25),(p75,p83,0.08),(p83,p95,0.12)]:
        if lo is not None and hi is not None and hi>lo:
            samples.extend(np.random.uniform(lo,hi,max(1,int(n*frac))))
    n_rem=n-len(samples)
    if n_rem>0:
        sigma=(p83-p17)/2.0 if (p83 and p17) else 1.0
        samples.extend(np.random.normal(p50,sigma*0.3,n_rem))
    return np.array(samples) if samples else None


def get_samples(all_proj, region, scenario, n=2000):
    if region not in all_proj or scenario not in all_proj[region]: return None
    data = all_proj[region][scenario]
    if isinstance(data, dict):
        if 'samples' in data:
            s=np.asarray(data['samples']).flatten(); return s[np.isfinite(s)]
        return _reconstruct_from_percentiles(data, n)
    s=np.asarray(data).flatten(); return s[np.isfinite(s)]


def compute_total_glaciers(all_proj, scenario):
    parts=[]
    for i in range(1,20):
        s=get_samples(all_proj,f'GLACIERS-{i}',scenario)
        if s is not None: parts.append(s)
    if not parts: return None
    ml=min(len(s) for s in parts)
    return np.sum([s[:ml] for s in parts],axis=0)


def compute_total_antarctica(all_proj, scenario):
    parts=[]
    for r in ['WAIS','EAIS','Peninsula']:
        s=get_samples(all_proj,r,scenario)
        if s is not None: parts.append(s)
    if len(parts)==3:
        ml=min(len(s) for s in parts)
        return np.sum([s[:ml] for s in parts],axis=0)
    return get_samples(all_proj,'AIS',scenario)


def compute_land_ice_total(all_proj, scenario):
    parts=[]
    for fn in [lambda: get_samples(all_proj,'GIS',scenario),
               lambda: compute_total_antarctica(all_proj,scenario),
               lambda: compute_total_glaciers(all_proj,scenario)]:
        v=fn()
        if v is not None: parts.append(v)
    if not parts: return None
    ml=min(len(v) for v in parts)
    return np.sum([v[:ml] for v in parts],axis=0)


def get_values(all_proj, region_key, scenario):
    if region_key=='GLACIERS_TOTAL':   return compute_total_glaciers(all_proj,scenario)
    if region_key=='ANTARCTICA_TOTAL': return compute_total_antarctica(all_proj,scenario)
    if region_key=='LAND_ICE_TOTAL':   return compute_land_ice_total(all_proj,scenario)
    return get_samples(all_proj,region_key,scenario)


# =============================================================================
# KDE + GAUSSIAN HELPERS
# =============================================================================

def fit_kde(values, n_pts=600, normalise=True):
    if values is None: return None,None
    v=np.asarray(values).flatten(); v=v[np.isfinite(v)]
    if len(v)<20: return None,None
    kde=gaussian_kde(v,bw_method='scott')
    lo=np.percentile(v,0.5); hi=np.percentile(v,99.5)
    pad=max((hi-lo)*0.10,0.5)
    x=np.linspace(lo-pad,hi+pad,n_pts); d=kde(x)
    if not normalise: d=d*len(v)
    return x,d


def gauss_from_percentiles(p05,p50,p95,x_lo=None,x_hi=None,n_pts=600):
    mu=float(p50); sigma=max(float(p95-p05)/2.0,1e-4)
    if x_lo is None: x_lo=mu-4.5*sigma
    if x_hi is None: x_hi=mu+4.5*sigma
    x=np.linspace(x_lo,x_hi,n_pts)
    return x,norm.pdf(x,mu,sigma)


def data_xlim(all_proj_list, rk, scenarios, percentile_clip=(0.5,99.5)):
    all_vals=[]
    for ap in all_proj_list:
        for scen in scenarios:
            v=get_values(ap,rk,scen)
            if v is not None and len(v)>0:
                all_vals.extend(v[np.isfinite(v)].tolist())
    if not all_vals: return None
    arr=np.array(all_vals)
    return float(np.percentile(arr,percentile_clip[0]))-5.0, \
           float(np.percentile(arr,percentile_clip[1]))+5.0


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def style_ax(ax, title, label, year,
             ylabel='Probability Density', fs=18):
    ax.set_xlabel(f'Sea level contribution at {year} (cm SLE)',
                  fontsize=fs, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=fs, labelpad=6)
    ax.set_title(f'{label})  {title}',
                 fontsize=fs+1, fontweight='bold', loc='left', pad=9)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=fs-2)


def scenario_legend(ax, scenarios=None, loc='upper right', fs=12):
    if scenarios is None: scenarios=SCENARIO_ORDER
    handles=[plt.Line2D([0],[0],color=SCENARIO_COLORS.get(s,'#888'),
                         lw=2.8,label=s) for s in scenarios]
    ax.legend(handles=handles, fontsize=fs, loc=loc,
              frameon=True, framealpha=0.95, edgecolor='#888',
              title='Scenario', title_fontsize=fs)


def make_fig():
    fig=plt.figure(figsize=(17,10))
    gs=gridspec.GridSpec(2,3,figure=fig,
                         left=0.08,right=0.91,top=0.89,bottom=0.18,
                         hspace=0.62,wspace=0.38)
    axes={rk:fig.add_subplot(gs[row,col]) for rk,_,_,row,col in PANELS}
    return fig,axes


def make_fig_1x3(figsize=(17,7)):
    fig=plt.figure(figsize=figsize)
    gs=gridspec.GridSpec(1,3,figure=fig,
                         left=0.07,right=0.91,top=0.86,bottom=0.22,
                         hspace=0.40,wspace=0.38)
    return fig,gs


def make_fig_3x3(n_rows,n_cols):
    fig=plt.figure(figsize=(7*n_cols,6*n_rows))
    gs=gridspec.GridSpec(n_rows,n_cols,figure=fig,
                         left=0.08,right=0.97,top=0.88,bottom=0.10,
                         hspace=0.55,wspace=0.32)
    return fig,gs


def save(fig, path):
    fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(f"    Saved: {path}")


# =============================================================================
# FIGURES 1–2
# =============================================================================

def fig1_pure(pure_proj, year):
    print(f"  Fig 1: Pure CVAE")
    fig,axes=make_fig()
    for rk,title,label,_,_ in PANELS:
        ax=axes[rk]
        xlims=data_xlim([pure_proj],rk,SCENARIO_ORDER)
        for scen in SCENARIO_ORDER:
            c=SCENARIO_COLORS[scen]; x,d=fit_kde(get_values(pure_proj,rk,scen))
            if x is None: continue
            ax.plot(x,d,color=c,lw=2.5,alpha=0.90)
            ax.fill_between(x,0,d,color=c,alpha=0.18)
        style_ax(ax,title,label,year)
        if xlims: ax.set_xlim(*xlims)
        if label=='a': scenario_legend(ax)
    fig.suptitle(f'Pure CVAE — {year} Sea Level Projections (FAIR Scenarios)',
                 fontsize=21,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig1_pure_tamsin_gaussian_{year}.png'))


def fig2_hybrid(hybrid_proj, year):
    print(f"  Fig 2: Hybrid CVAE")
    fig,axes=make_fig()
    for rk,title,label,_,_ in PANELS:
        ax=axes[rk]
        xlims=data_xlim([hybrid_proj],rk,SCENARIO_ORDER)
        for scen in SCENARIO_ORDER:
            c=SCENARIO_COLORS[scen]; x,d=fit_kde(get_values(hybrid_proj,rk,scen))
            if x is None: continue
            ax.plot(x,d,color=c,lw=2.5,alpha=0.90)
            ax.fill_between(x,0,d,color=c,alpha=0.18)
        style_ax(ax,title,label,year)
        if xlims: ax.set_xlim(*xlims)
        if label=='a': scenario_legend(ax)
    fig.suptitle(f'Hybrid CVAE — {year} Sea Level Projections',
                 fontsize=21,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig2_hybrid_tamsin_gaussian_{year}.png'))


# =============================================================================
# FIGURE 3 — Pure vs Hybrid
# CHANGES:
#   - Font sizes increased to fs=24
#   - LAND_ICE_TOTAL panel: fill_between added (Pure solid fill, Hybrid lighter)
#   - Peninsula and WAIS panels: lines only (unchanged)
# =============================================================================

def fig3_pure_vs_hybrid(pure_proj, hybrid_proj, year):
    """
    3-panel: Peninsula (lines only) | WAIS (lines only) | Total Land Ice (filled).
    Larger fonts (fs=24). Legend in panel a only.
    """
    print(f"  Fig 3: Pure vs Hybrid — Peninsula | WAIS | Total Land Ice")
    FIG3_SCENARIOS = SCENARIO_ORDER
    FS = 16   # font size — reduced to keep x-labels fully visible

    fig, gs = make_fig_1x3(figsize=(21, 7.5))

    for rk, title, label, col in FIG3_PANELS:
        ax = fig.add_subplot(gs[0, col])

        xlims = data_xlim([pure_proj, hybrid_proj], rk, FIG3_SCENARIOS)
        xmin_override = FIG3_XMIN.get(rk)
        if xlims and xmin_override is not None:
            xlims = (max(xlims[0], xmin_override), xlims[1])
        elif xmin_override is not None:
            xlims = (xmin_override, xlims[1] if xlims else 60)

        for scen in FIG3_SCENARIOS:
            c = SCENARIO_COLORS[scen]
            x_p, d_p = fit_kde(get_values(pure_proj,   rk, scen))
            x_h, d_h = fit_kde(get_values(hybrid_proj, rk, scen))

            if rk == 'LAND_ICE_TOTAL':
                # ── Total Land Ice: Pure = line only; Hybrid = fill_between ─
                if x_p is not None:
                    ax.plot(x_p, d_p, color=c, lw=2.8, ls='-',  alpha=0.92)
                if x_h is not None:
                    ax.plot(x_h, d_h, color=c, lw=2.8, ls='--', alpha=0.92)
                    ax.fill_between(x_h, 0, d_h, color=c, alpha=0.18)
            else:
                # ── Peninsula and WAIS: lines only ─────────────────────────
                if x_p is not None:
                    ax.plot(x_p, d_p, color=c, lw=2.8, ls='-',  alpha=0.90)
                if x_h is not None:
                    ax.plot(x_h, d_h, color=c, lw=2.8, ls='--', alpha=0.90)

        style_ax(ax, title, label, year, fs=FS)
        if xlims:
            ax.set_xlim(*xlims)

        # Combined legend — panel a only
        if label == 'a':
            handles = []
            for s in FIG3_SCENARIOS:
                handles.append(plt.Line2D([0],[0],
                    color=SCENARIO_COLORS.get(s,'#888'), lw=2.8, ls='-', label=s))
            handles.append(plt.Line2D([],[],color='none',label=''))
            handles.append(plt.Line2D([0],[0],color='#333',lw=2.8,ls='-',
                                       label='Pure CVAE'))
            handles.append(plt.Line2D([0],[0],color='#333',lw=2.8,ls='--',
                                       label='Hybrid CVAE'))
            ax.legend(handles=handles, fontsize=15, loc='upper right',
                      frameon=True, framealpha=0.95, edgecolor='#ccc',
                      handlelength=2.4, labelspacing=0.50)

    fig.suptitle(
        f'Pure CVAE vs Hybrid CVAE — {year} Sea Level Projections',
        fontsize=23, fontweight='bold')
    save(fig, os.path.join(OUTPUT_DIR, f'fig3_pure_vs_hybrid_{year}.png'))


# =============================================================================
# FIGURES 4–5
# =============================================================================

def fig4_ours_vs_edwards(pure_proj, hybrid_proj, year):
    print(f"  Fig 4: Ours pooled vs Edwards 2021")
    edwards=EDWARDS_2100 if year=='2100' else EDWARDS_2050
    fig,axes=make_fig()
    for rk,title,label,_,_ in PANELS:
        ax=axes[rk]
        xlims=data_xlim([pure_proj,hybrid_proj],rk,SCENARIO_ORDER)
        for scen in SCENARIO_ORDER:
            c=SCENARIO_COLORS[scen]
            parts=[v for v in [get_values(pure_proj,rk,scen),
                                get_values(hybrid_proj,rk,scen)] if v is not None]
            if parts:
                ml=min(len(v) for v in parts)
                pooled=np.concatenate([v[:ml] for v in parts])
                x,d=fit_kde(pooled)
                if x is not None:
                    ax.plot(x,d,color=c,lw=2.5,alpha=0.90)
                    ax.fill_between(x,0,d,color=c,alpha=0.16)
            if scen in edwards and rk in edwards[scen]:
                p05,p50,p95=edwards[scen][rk]
                xlo=xlims[0]-2 if xlims else p50-15
                xhi=xlims[1]+2 if xlims else p50+15
                xe,de=gauss_from_percentiles(p05,p50,p95,xlo,xhi)
                ax.plot(xe,de,color=c,lw=1.8,ls='--',alpha=0.88)
        style_ax(ax,title,label,year)
        if xlims: ax.set_xlim(*xlims)
        if label=='a': scenario_legend(ax)
        if label=='b':
            ax.legend(handles=[
                plt.Line2D([0],[0],color='#444',lw=2.5,ls='-',label='Our models (pooled)'),
                mpatches.Patch(facecolor='#999',alpha=0.20,label='Our uncertainty'),
                plt.Line2D([0],[0],color='#444',lw=1.8,ls='--',label='Edwards et al. 2021'),
            ],fontsize=12,loc='upper right',frameon=True,framealpha=0.95,
               edgecolor='#888',title='Source',title_fontsize=12)
    fig.suptitle(f'Our CVAE Models vs Edwards et al. 2021 — {year}',
                 fontsize=21,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig4_ours_vs_edwards_{year}.png'))


def fig5_pure_vs_edwards(pure_proj, year):
    print(f"  Fig 5: Pure vs Edwards 2021")
    edwards=EDWARDS_2100 if year=='2100' else EDWARDS_2050
    fig,axes=make_fig()
    for rk,title,label,_,_ in PANELS:
        ax=axes[rk]
        xlims=data_xlim([pure_proj],rk,SCENARIO_ORDER)
        for scen in SCENARIO_ORDER:
            c=SCENARIO_COLORS[scen]
            x,d=fit_kde(get_values(pure_proj,rk,scen))
            if x is not None:
                ax.plot(x,d,color=c,lw=2.5,alpha=0.90)
                ax.fill_between(x,0,d,color=c,alpha=0.18)
            if scen in edwards and rk in edwards[scen]:
                p05,p50,p95=edwards[scen][rk]
                xlo=xlims[0]-2 if xlims else p50-15
                xhi=xlims[1]+2 if xlims else p50+15
                xe,de=gauss_from_percentiles(p05,p50,p95,xlo,xhi)
                ax.plot(xe,de,color=c,lw=2.5,ls='--',alpha=0.95)
                ax.axvline(p50,color=c,lw=1.2,ls=':',alpha=0.70,zorder=2)
        style_ax(ax,title,label,year)
        if xlims: ax.set_xlim(*xlims)
        if label=='a': scenario_legend(ax)
        if label=='b':
            ax.legend(handles=[
                plt.Line2D([0],[0],color='#444',lw=2.5,ls='-',label='Pure CVAE'),
                plt.Line2D([0],[0],color='#444',lw=2.5,ls='--',label='Edwards et al. 2021'),
                plt.Line2D([0],[0],color='#444',lw=1.2,ls=':',label='Edwards median'),
            ],fontsize=11,loc='upper right',frameon=True,framealpha=0.95,
               edgecolor='#888',title='Source',title_fontsize=11)
    fig.suptitle(f'Pure CVAE vs Edwards et al. 2021 — {year}',
                 fontsize=21,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig5_pure_vs_edwards_{year}.png'))


# =============================================================================
# FIGURE 6 — Hybrid vs Edwards
# CHANGES:
#   - IPCC lines: solid (ls='-'), thinner (lw=1.8), slightly transparent
#   - Legend: ONLY Edwards et al. 2021 + IPCC AR6 median (no scenario colors,
#             no Hybrid CVAE label)
#   - Font sizes increased to fs=23
# =============================================================================

def _add_ipcc_lines(ax, rk, year, xlims):
    """
    IPCC AR6 2100 median vertical lines — solid, thin, scenario-colored.
    Only drawn for year='2100'.
    """
    if year != '2100' or rk not in IPCC_2100_MEDIANS:
        return

    for scen in ['SSP1-1.9', 'SSP5-8.5']:
        if scen not in IPCC_2100_MEDIANS[rk]:
            continue
        val = IPCC_2100_MEDIANS[rk][scen]
        c   = SCENARIO_COLORS[scen]
        if xlims and (val < xlims[0] or val > xlims[1]):
            continue
        # ── Solid continuous line, reduced thickness ──────────────────────
        ax.axvline(val, color=c, lw=1.8, ls='-', alpha=0.80, zorder=6)


def fig6_hybrid_vs_edwards(hybrid_proj, year):
    """
    Figure 6: Hybrid CVAE (solid fill) vs Edwards 2021 (dashed).
    IPCC AR6 median lines: solid, lw=1.8, colored by scenario.
    Legend: Edwards et al. 2021 + IPCC AR6 median only.
    Font size: fs=23.
    """
    print(f"  Fig 6: Hybrid vs Edwards 2021 + IPCC AR6 lines")
    edwards     = EDWARDS_2100 if year == '2100' else EDWARDS_2050
    panel_xlims = PANEL_XLIMS_2100 if year == '2100' else PANEL_XLIMS_2050
    FS          = 15   # font size — reduced to keep x-labels fully visible
    fig, axes   = make_fig()

    for rk, title, label, _, _ in PANELS:
        ax = axes[rk]

        fixed = panel_xlims.get(rk)
        if fixed:
            x_lo, x_hi = fixed
        else:
            x_all = []
            for scen in SCENARIO_ORDER:
                v = get_values(hybrid_proj, rk, scen)
                if v is not None and len(v) >= 20:
                    x_all += [float(np.percentile(v,0.5)),
                               float(np.percentile(v,99.5))]
                if scen in edwards and rk in edwards[scen]:
                    p05,p50,p95 = edwards[scen][rk]
                    sigma = max((p95-p05)/2.0,1e-4)
                    x_all += [p50-4.5*sigma, p50+4.5*sigma]
            if not x_all:
                style_ax(ax,title,label,year,fs=FS); continue
            pad  = (max(x_all)-min(x_all))*0.05
            x_lo = min(x_all)-pad
            x_hi = max(x_all)+pad

        x_grid = np.linspace(x_lo, x_hi, 700)

        # ── KDE curves ──────────────────────────────────────────────────────
        for scen in SCENARIO_ORDER:
            c = SCENARIO_COLORS[scen]
            v = get_values(hybrid_proj, rk, scen)
            if v is not None and len(v) >= 20:
                kde = gaussian_kde(v[np.isfinite(v)], bw_method='scott')
                d   = kde(x_grid)
                ax.plot(x_grid, d, color=c, lw=2.5, ls='-',  alpha=0.90)
                ax.fill_between(x_grid, 0, d, color=c, alpha=0.18)
            if scen in edwards and rk in edwards[scen]:
                p05,p50,p95 = edwards[scen][rk]
                sigma = max((p95-p05)/2.0, 1e-4)
                de = norm.pdf(x_grid, loc=p50, scale=sigma)
                ax.plot(x_grid, de, color=c, lw=2.5, ls='--', alpha=0.95)

        # ── IPCC AR6 lines: solid + thin ─────────────────────────────────
        _add_ipcc_lines(ax, rk, year, (x_lo, x_hi))

        style_ax(ax, title, label, year, ylabel='Probability Density', fs=FS)
        ax.set_xlim(x_lo, x_hi)

        # ── Legend: scenarios + Hybrid CVAE + Edwards + IPCC median ────────
        if label == 'a':
            handles = []
            for s in SCENARIO_ORDER:
                handles.append(plt.Line2D([0],[0],
                    color=SCENARIO_COLORS.get(s,'#888'), lw=2.5, ls='-', label=s))
            handles.append(plt.Line2D([],[],color='none',label=''))
            handles.append(plt.Line2D([0],[0],color='#333',lw=2.5,ls='-',
                                       label='Hybrid CVAE'))
            handles.append(plt.Line2D([0],[0],color='#333',lw=2.5,ls='--',
                                       label='Edwards'))
            if year == '2100':
                handles.append(plt.Line2D([0],[0],color='#333',lw=1.8,ls='-',
                                           label='IPCC median'))
            ax.legend(handles=handles, fontsize=12, loc='upper right',
                      frameon=True, framealpha=0.95, edgecolor='#ccc',
                      handlelength=2.0, labelspacing=0.40)

    fig.suptitle(
        f'Hybrid CVAE vs Edwards et al. 2021 — {year} Sea Level Projections',
        fontsize=21, fontweight='bold')
    save(fig, os.path.join(OUTPUT_DIR, f'fig6_hybrid_vs_edwards_{year}.png'))


# =============================================================================
# FIGURE 7
# =============================================================================

def fig7_pure_vs_hybrid_focused(pure_proj, hybrid_proj, year):
    print(f"  Fig 7: Pure vs Hybrid — 3×3 (NOT normalised)")
    n_rows,n_cols=len(FOCUS_REGIONS),len(FOCUS_SCENARIOS)
    fig,gs=make_fig_3x3(n_rows,n_cols)
    panel_labels=[['a','b','c'],['d','e','f'],['g','h','i']]
    for ri,(rk,rname) in enumerate(FOCUS_REGIONS):
        xlims=data_xlim([pure_proj,hybrid_proj],rk,FOCUS_SCENARIOS)
        for si,scen in enumerate(FOCUS_SCENARIOS):
            ax=fig.add_subplot(gs[ri,si]); c=SCENARIO_COLORS[scen]
            x_p,d_p=fit_kde(get_values(pure_proj,  rk,scen),normalise=False)
            x_h,d_h=fit_kde(get_values(hybrid_proj,rk,scen),normalise=False)
            if x_p is not None:
                ax.plot(x_p,d_p,color=c,lw=2.6,ls='-', alpha=0.92,zorder=3)
                ax.fill_between(x_p,0,d_p,color=c,alpha=0.20,zorder=2)
            if x_h is not None:
                ax.plot(x_h,d_h,color=c,lw=2.6,ls='--',alpha=0.92,zorder=4)
            lbl=panel_labels[ri][si]
            ax.set_xlabel(f'SLR at {year} (cm SLE)',fontsize=17,labelpad=5)
            ax.set_ylabel('Raw Density',fontsize=17,labelpad=5)
            ax.set_title(f'{lbl})  {rname} — {scen}',
                         fontsize=18,fontweight='bold',loc='left',pad=8)
            ax.set_ylim(bottom=0); ax.tick_params(labelsize=14)
            if xlims: ax.set_xlim(*xlims)
            if ri==0 and si==0:
                ax.legend(handles=[
                    plt.Line2D([0],[0],color='#333',lw=2.6,ls='-', label='Pure CVAE'),
                    mpatches.Patch(facecolor='#aaa',alpha=0.25,label='Pure uncertainty'),
                    plt.Line2D([0],[0],color='#333',lw=2.6,ls='--',label='Hybrid CVAE'),
                ],fontsize=13,loc='upper right',frameon=True,
                   framealpha=0.95,edgecolor='#888',title='Model',title_fontsize=12)
    fig.suptitle(
        f'Pure CVAE vs Hybrid CVAE — {year}\n'
        f'Greenland | Antarctica | West Antarctica  ×  SSP1-1.9 | NDC | SSP5-8.5\n'
        f'(Un-normalised density)',fontsize=19,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig7_pure_vs_hybrid_focused_{year}.png'))


# =============================================================================
# FIGURE 8
# =============================================================================

def fig8_hybrid_vs_edwards_focused(hybrid_proj, year):
    print(f"  Fig 8: Hybrid vs Edwards — 3×3 (NORMALISED)")
    edwards=EDWARDS_2100 if year=='2100' else EDWARDS_2050
    panel_xlims=PANEL_XLIMS_2100 if year=='2100' else PANEL_XLIMS_2050
    n_rows,n_cols=len(FOCUS_REGIONS),len(FOCUS_SCENARIOS)
    fig,gs=make_fig_3x3(n_rows,n_cols)
    panel_labels=[['a','b','c'],['d','e','f'],['g','h','i']]
    for ri,(rk,rname) in enumerate(FOCUS_REGIONS):
        fixed=panel_xlims.get(rk)
        xlims=fixed if fixed else data_xlim([hybrid_proj],rk,FOCUS_SCENARIOS)
        for si,scen in enumerate(FOCUS_SCENARIOS):
            ax=fig.add_subplot(gs[ri,si]); c=SCENARIO_COLORS[scen]
            x_h,d_h=fit_kde(get_values(hybrid_proj,rk,scen),normalise=True)
            if x_h is not None:
                ax.plot(x_h,d_h,color=c,lw=2.6,ls='-', alpha=0.92,zorder=3)
                ax.fill_between(x_h,0,d_h,color=c,alpha=0.20,zorder=2)
            if scen in edwards and rk in edwards[scen]:
                p05,p50,p95=edwards[scen][rk]
                xlo=xlims[0] if xlims else p50-15
                xhi=xlims[1] if xlims else p50+15
                xe,de=gauss_from_percentiles(p05,p50,p95,xlo,xhi)
                ax.plot(xe,de,color=c,lw=2.2,ls='--',alpha=0.92,zorder=4)
                ax.axvline(p50,color=c,lw=1.0,ls=':',alpha=0.55)
            lbl=panel_labels[ri][si]
            ax.set_xlabel(f'SLR at {year} (cm SLE)',fontsize=17,labelpad=5)
            ax.set_ylabel('Probability Density',fontsize=17,labelpad=5)
            ax.set_title(f'{lbl})  {rname} — {scen}',
                         fontsize=18,fontweight='bold',loc='left',pad=8)
            ax.set_ylim(bottom=0); ax.tick_params(labelsize=14)
            if xlims: ax.set_xlim(*xlims)
            if ri==0 and si==0:
                ax.legend(handles=[
                    plt.Line2D([0],[0],color='#333',lw=2.6,ls='-', label='Hybrid CVAE'),
                    mpatches.Patch(facecolor='#aaa',alpha=0.25,label='Hybrid uncertainty'),
                    plt.Line2D([0],[0],color='#333',lw=2.2,ls='--',label='Edwards et al. 2021'),
                    plt.Line2D([0],[0],color='#333',lw=1.0,ls=':',label='Edwards median'),
                ],fontsize=13,loc='upper right',frameon=True,
                   framealpha=0.95,edgecolor='#888',title='Source',title_fontsize=12)
    fig.suptitle(
        f'Hybrid CVAE vs Edwards et al. 2021 — {year}\n'
        f'Greenland | Antarctica | West Antarctica  ×  SSP1-1.9 | NDC | SSP5-8.5\n'
        f'(Normalised probability density — area = 1)',
        fontsize=19,fontweight='bold')
    save(fig,os.path.join(OUTPUT_DIR,f'fig8_hybrid_vs_edwards_focused_{year}.png'))


# =============================================================================
# SUMMARY TABLE
# =============================================================================

def summary_table(pure_proj, hybrid_proj, year):
    edwards=EDWARDS_2100 if year=='2100' else EDWARDS_2050
    path=os.path.join(OUTPUT_DIR,f'three_way_summary_{year}.txt')
    panel_regions=[
        ('GIS','Greenland'),('ANTARCTICA_TOTAL','Total Antarctica'),
        ('WAIS','West Antarctica'),('GLACIERS_TOTAL','Total Glaciers'),
        ('GLACIERS-3','Arctic Canada N.'),('LAND_ICE_TOTAL','Total Land Ice'),
    ]
    def fmt_ours(ap,rk,scen):
        v=get_values(ap,rk,scen)
        if v is None or len(v)<5: return 'N/A'
        p05,p50,p95=(np.percentile(v,q) for q in [5,50,95])
        return f'{p50:6.2f} [{p05:6.2f}, {p95:6.2f}]'
    def fmt_edwards(rk,scen):
        if scen not in edwards or rk not in edwards[scen]: return 'N/A'
        p05e,p50e,p95e=edwards[scen][rk]
        return f'{p50e:6.2f} [{p05e:6.2f}, {p95e:6.2f}]'
    ncp=sum(1 for r in pure_proj.values() for k in r if k.startswith('CESM'))
    nch=sum(1 for r in hybrid_proj.values() for k in r if k.startswith('CESM'))
    nr=max(len(pure_proj),len(hybrid_proj),1)
    print(f"    CESM loaded — Pure:{ncp//nr}/region | Hybrid:{nch//nr}/region")
    col_w=30; W=22+2+col_w+2+col_w+2+col_w
    with open(path,'w') as f:
        f.write('='*W+'\n')
        f.write(f'THREE-WAY COMPARISON -- {year}   cm SLE\n')
        f.write(f'All columns: p50 [p5, p95]  (90% confidence interval)\n')
        f.write('='*W+'\n')
        f.write(f"{'Region':<22}  "
                f"{'P-CVAE  p50 [p5, p95]':^{col_w}}  "
                f"{'H-CVAE  p50 [p5, p95]':^{col_w}}  "
                f"{'Edwards p50 [p5, p95]':^{col_w}}\n")
        f.write('-'*W+'\n')
        for scen in ALL_SCENARIOS:
            f.write(f'\n{scen}\n')
            for rk,disp in panel_regions:
                f.write(f"  {disp:<20}  "
                        f"{fmt_ours(pure_proj,rk,scen):<{col_w}}  "
                        f"{fmt_ours(hybrid_proj,rk,scen):<{col_w}}  "
                        f"{fmt_edwards(rk,scen):<{col_w}}\n")
    print(f"    Saved: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print('\n'+'='*80)
    print('GENERATING COMPARISON FIGURES')
    print(f'  Output -> {OUTPUT_DIR}/')
    print('='*80)
    for year in ['2100','2050']:
        print(f'\n--- {year} ---')
        pure_proj   = load_projections(PURE_DIR,   year)
        hybrid_proj = load_projections(HYBRID_DIR, year)
        hp=bool(pure_proj); hh=bool(hybrid_proj)
        if not hp: print(f'  ⚠️  No Pure CVAE data for {year}')
        if not hh: print(f'  ⚠️  No Hybrid CVAE data for {year}')
        summary_table(pure_proj if hp else {}, hybrid_proj if hh else {}, year)
        if not hp and not hh:
            print(f'  No figure data — skipping'); continue
        if hp:        fig1_pure(pure_proj, year)
        if hh:        fig2_hybrid(hybrid_proj, year)
        if hp and hh: fig3_pure_vs_hybrid(pure_proj, hybrid_proj, year)
        fig4_ours_vs_edwards(pure_proj if hp else {}, hybrid_proj if hh else {}, year)
        if hp:        fig5_pure_vs_edwards(pure_proj, year)
        if hh:        fig6_hybrid_vs_edwards(hybrid_proj, year)
        if hp and hh: fig7_pure_vs_hybrid_focused(pure_proj, hybrid_proj, year)
        if hh:        fig8_hybrid_vs_edwards_focused(hybrid_proj, year)
    print('\n'+'='*80+'\nDONE\n'+'='*80)

if __name__ == '__main__':
    main()