# =====================================================================
# STEP 4 - THE METHOD: shift-robust HIERARCHICAL CONDITIONAL conformal
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=40.0; DECAY=6.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> run make_fc_main.py first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; Yv=Y.values; names=list(Y.columns)
hodA=idx.hour.values; dw=idx.dayofweek.values; HOW=dw*24+hodA
temp=Wt['Temperature'].values if 'Temperature' in Wt.columns else Wt.iloc[:,0].values
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
ts=idx.to_series(); monday=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp('2021-03-01',tz=idx.tz))&(idx<=pd.Timestamp('2023-03-20',tz=idx.tz))]
O=np.array([idx.get_loc(t) for t in monday.index]); start=int(np.searchsorted(idx[O],pd.Timestamp('2021-10-04',tz=idx.tz))); nO=len(O); times=idx[O]
D=np.load('fc_main.npz'); F=D['yh']; yt=D['yt']

def cq(s):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-A))/n),method='higher')
def wq(s,w,alpha=A):
    m=~np.isnan(s)&~np.isnan(w); s=s[m];w=w[m]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max())
    j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else s[-1]

rows=[]      # per-hour: season, k, hour, cov_base, cov_hcc, w_base, w_hcc
day=[]       # per-day: season, base_all24, hcc_all24, hccJ_all24
for i in range(start,nO):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hodA[cpos]//6
    hb=hodA[pos]//6; hh=hodA[pos]
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext])
    eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); ew=np.exp(-eage/DECAY)
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh))or np.all(np.isnan(y)): continue
        # ---- baseline Const+ToD ----
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); q=cq(Rc); loB=np.maximum(yh-q,0).copy(); hiB=(yh+q).copy()
        for b6 in range(4):
            qb=cq(Rc[cblk==b6]) if (cblk==b6).sum()>10 else q; mb=hb==b6
            loB[:n][mb]=np.maximum(yh[:n][mb]-qb,0); hiB[:n][mb]=yh[:n][mb]+qb
        # ---- HCC per-hour quantiles ----
        Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        n_h={}; qh=np.zeros(24)
        for hr in range(24):
            m_own=eh==hr; m_par=(eh//6)==(hr//6)
            n_own=m_own.sum(); n_par=m_par.sum()
            s_own,w_own=Re[m_own],ew[m_own]
            s_par,w_par=Re[m_par],ew[m_par]*(TAU/(n_own+TAU))
            s_gp ,w_gp =Re,       ew*(TAU/(n_own+TAU))*(TAU/(n_par+TAU))
            qh[hr]=wq(np.concatenate([s_own,s_par,s_gp]),np.concatenate([w_own,w_par,w_gp]))
        q0=qh[hh]  # per test hour
        loH=np.maximum(yh[:n]-q0,0); hiH=yh[:n]+q0
        # ---- HCC joint-day: gamma = conformal quantile of per-day max normalised residual ----
        gam=1.0
        try:
            dm=[]
            for j in ext:
                p2=np.arange(O[j],O[j]+H); rr=np.abs(yt[j,k]-F[j,k]); hh2=hodA[p2]
                for dd in range(7):
                    sl=slice(dd*24,dd*24+24); 
                    if np.isfinite(rr[sl]).sum()==24:
                        norm=rr[sl]/np.clip(qh[hh2[sl]],1e-6,None); dm.append(np.nanmax(norm))
            if len(dm)>=20: gam=cq(np.array(dm))
        except Exception: gam=1.0
        loJ=np.maximum(yh[:n]-gam*q0,0); hiJ=yh[:n]+gam*q0
        # ---- record ----
        ok=np.isfinite(y)&np.isfinite(loB)
        cB=((y>=loB)&(y<=hiB)); cH=np.concatenate([((y[:n]>=loH)&(y[:n]<=hiH)),[]])[:n]
        cHj=((y[:n]>=loJ)&(y[:n]<=hiJ))
        for t in range(n):
            if ok[t]: rows.append((seas,k,int(hh[t]),int(cB[t]),int((y[t]>=loH[t])&(y[t]<=hiH[t])),float(hiB[t]-loB[t]),float(hiH[t]-loH[t]),float(hiJ[t]-loJ[t])))
        for dd in range(min(7,n//24)):
            sl=slice(dd*24,dd*24+24); mm=ok[sl]
            if mm.sum()<24: continue
            day.append((seas,int(cB[sl].all()),int(((y[:n]>=loH)&(y[:n]<=hiH))[sl].all()),int(((y[:n]>=loJ)&(y[:n]<=hiJ))[sl].all())))
    if i%15==0: print('[step4]',i,nO,flush=True)
R=pd.DataFrame(rows,columns=['season','k','hour','cB','cH','wB','wH','wJ'])
DAY=pd.DataFrame(day,columns=['season','baseD','hccD','hccJD'])
def by_season(col):
    out={}
    for s in ['winter','spring','summer','autumn']:
        g=R[R.season==s]; z=g.groupby('k')[col].mean(); out[s]=(g[col].mean(),z.min())
    return out
print('\n==== STEP 4: HCC vs baseline (XGBoost, nominal 90%) ====')
print('coverage by season  [base -> HCC]  (overall ; worst-zone):')
b=by_season('cB'); h=by_season('cH')
for s in ['winter','spring','summer','autumn']:
    print(f'  {s:>7}: {b[s][0]:.3f}->{h[s][0]:.3f}   worst-zone {b[s][1]:.3f}->{h[s][1]:.3f}')
# cells zone x hour x season
for lab,col in [('base','cB'),('HCC','cH')]:
    R['cell']=R.k.astype(str)+'|'+R.hour.astype(str)+'|'+R.season; cc=R.groupby('cell')[col].mean()
    print(f'  cells {lab}: sd={cc.std():.3f}  5th pct={cc.quantile(.05):.3f}  frac<0.85={(cc<0.85).mean():.2f}')
print(f'\noverall coverage: base {R.cB.mean():.3f} / HCC {R.cH.mean():.3f}   mean width: base {R.wB.mean():.2f} / HCC {R.wH.mean():.2f}')
print(f'whole-day coverage: base {DAY.baseD.mean():.3f} / HCC-perhour {DAY.hccD.mean():.3f} / HCC-JOINT {DAY.hccJD.mean():.3f}   (joint width x{R.wJ.mean()/R.wH.mean():.2f} vs per-hour)')
R.to_csv('step4_percell.csv',index=False); DAY.to_csv('step4_wholeday.csv',index=False)
print('[step4] saved step4_percell.csv, step4_wholeday.csv')
