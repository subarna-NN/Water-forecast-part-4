# =====================================================================
# SHIFT / CONDITIONAL-COVERAGE DIAGNOSTICS 
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> run make_fc_main.py first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; Yv=Y.values; names=list(Y.columns)
hod=idx.hour.values; dw=idx.dayofweek.values; HOW=dw*24+hod
temp=Wt['Temperature'].values if 'Temperature' in Wt.columns else Wt.iloc[:,0].values
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
ts=idx.to_series(); monday=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp('2021-03-01',tz=idx.tz))&(idx<=pd.Timestamp('2023-03-20',tz=idx.tz))]
O=np.array([idx.get_loc(t) for t in monday.index]); start=int(np.searchsorted(idx[O],pd.Timestamp('2021-10-04',tz=idx.tz))); nO=len(O); times=idx[O]
D=np.load('fc_main.npz'); F=D['yh']; yt=D['yt']
def cq(s):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-A))/n),method='higher')
def wcq(s,w,alpha=A):
    ok=~np.isnan(s); s=s[ok];w=w[ok]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max()); j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else np.inf

rows=[]; rows_rec=[]; dayrec=[]; dvol=[]
for i in range(start,nO):
    o=O[i]; ci=list(range(i-CALW,i)); pos=np.arange(o,min(o+H,len(idx))); n=len(pos)
    cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hod[cpos]//6; hb=hod[pos]//6; hh=hod[pos]
    seas=season_of(times[i].month); tw=np.nanmean(temp[pos])
    ext=list(range(max(0,i-3*CALW),i)); eblk=np.concatenate([(hod[np.arange(O[j],O[j]+H)]//6) for j in ext]) if ext else np.array([])
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh))or np.all(np.isnan(y)): continue
        Rc=(yt[ci,k]-F[ci,k]).ravel(); q=cq(np.abs(Rc))
        lo=np.maximum(yh-q,0).copy(); hi=(yh+q).copy()
        for b6 in range(4):
            qb=cq(np.abs(Rc)[cblk==b6]) if (cblk==b6).sum()>10 else q; mb=hb==b6
            lo[:n][mb]=np.maximum(yh[:n][mb]-qb,0); hi[:n][mb]=yh[:n][mb]+qb
        cov=((y>=lo)&(y<=hi)); ok=np.isfinite(y)&np.isfinite(lo)
        # recency-weighted ToD (ITEM 2)
        Rext=(yt[ext,k]-F[ext,k]).ravel(); wage=np.repeat([(i-j) for j in ext],H); ww=np.exp(-wage/4.0)
        loR=yh.astype(float).copy(); hiR=yh.astype(float).copy()
        for b6 in range(4):
            qb=wcq(np.abs(Rext)[eblk==b6],ww[eblk==b6]) if (eblk==b6).sum()>10 else q; mb=hb==b6
            loR[:n][mb]=np.maximum(yh[:n][mb]-qb,0); hiR[:n][mb]=yh[:n][mb]+qb
        covR=((y>=loR)&(y<=hiR))
        for hgt in range(n):
            if ok[hgt]:
                rows.append((i,k,int(hh[hgt]),seas,float(tw),int(cov[hgt])))
                rows_rec.append((seas,k,int(covR[hgt])))
        for dd in range(min(7,n//24)):
            sl=slice(dd*24,dd*24+24)
            if np.isfinite(y[sl]).sum()<24: continue
            dayrec.append((seas,int(cov[sl].all())))
            dres=[ (yt[j,k][sl].sum()-F[j,k][sl].sum()) for j in ci if np.isfinite(yt[j,k][sl]).sum()==24 ]
            if len(dres)>=5:
                qd=cq(np.abs(np.array(dres))); DFd=yh[sl].sum()
                dvol.append((seas,y[sl].sum(),lo[sl].sum(),hi[sl].sum(),max(DFd-qd,0),DFd+qd))
R=pd.DataFrame(rows,columns=['i','k','hour','season','temp','cov'])
RR=pd.DataFrame(rows_rec,columns=['season','k','cov'])
wk=R.groupby('i')['temp'].first(); R['hot']=R['i'].isin(set(wk[wk>=wk.quantile(.90)].index))
R['schange']=R['i'].isin(set(i for i in R['i'].unique() if times[i].month in {3,6,9,12}))
def cw(df): z=df.groupby('k')['cov'].mean(); return df['cov'].mean(),z.min(),names[int(z.idxmin())]
print('==== DIAGNOSTICS (XGBoost, Const+ToD, nominal 90%) ====')
print('ITEM 1 - coverage under shift (base) and ITEM 2 - with recency fix:')
for s in ['winter','spring','summer','autumn']:
    g=R[R.season==s]; m,wz,zn=cw(g); gr=RR[RR.season==s]; mr=gr['cov'].mean(); zr=gr.groupby('k')['cov'].mean().min()
    print(f'  {s:>7}: base cov={m:.3f} (worst {wz:.3f} {zn}) | recency cov={mr:.3f} (worst {zr:.3f})')
for lab,msk in [('hottest 10% wks',R.hot),('season-change wks',R.schange)]:
    m,wz,zn=cw(R[msk]); print(f'  {lab:>16}: base cov={m:.3f} (worst {wz:.3f} {zn})')
m,wz,zn=cw(R); print(f'  OVERALL         : base cov={m:.3f} (worst {wz:.3f} {zn})')
DR=pd.DataFrame(dayrec,columns=['season','all24'])
print(f'\nITEM 3a - whole-day coverage: {DR["all24"].mean():.3f} of days cover all 24 hours  ('+", ".join(f"{s} {g['all24'].mean():.2f}" for s,g in DR.groupby('season'))+')')
DV=pd.DataFrame(dvol,columns=['season','DT','slo','shi','dlo','dhi'])
print('ITEM 3b - daily-volume intervals (target 0.90):')
print(f'   sum-of-hourly-edges   : coverage={((DV.DT>=DV.slo)&(DV.DT<=DV.shi)).mean():.3f}  width={ (DV.shi-DV.slo).mean():.1f}')
print(f'   direct daily conformal: coverage={((DV.DT>=DV.dlo)&(DV.DT<=DV.dhi)).mean():.3f}  width={ (DV.dhi-DV.dlo).mean():.1f}')
R['cell']=R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']; cc=R.groupby('cell')['cov'].agg(['mean','count'])
print(f'\nITEM 4 - cells: {len(cc)} zone×hour×season cells, median pts≈{cc["count"].median():.0f}; coverage sd={cc["mean"].std():.3f}, 5th pct={cc["mean"].quantile(.05):.3f}, frac<0.85={(cc["mean"]<0.85).mean():.2f}')
# save results for the repo
R.to_csv('diag_percell.csv',index=False); cc.to_csv('diag_cells.csv'); DR.to_csv('diag_wholeday.csv',index=False); DV.to_csv('diag_dailyvolume.csv',index=False)
print('\n[diag] saved diag_percell.csv, diag_cells.csv, diag_wholeday.csv, diag_dailyvolume.csv')
