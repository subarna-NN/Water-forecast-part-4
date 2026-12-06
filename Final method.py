# =====================================================================
# STEP 5 - FINAL INTEGRATED METHOD + FULL EVALUATION
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=40.0; DECAY=6.0; SIGMA_T=3.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> run make_fc_main.py first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; Yv=Y.values; names=list(Y.columns)
hodA=idx.hour.values; dw=idx.dayofweek.values
temp=(Wt['Temperature'] if 'Temperature' in Wt.columns else Wt.iloc[:,0]).values.astype(float); temp=np.where(np.isfinite(temp),temp,np.nanmean(temp))
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
ts=idx.to_series(); monday=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp('2021-03-01',tz=idx.tz))&(idx<=pd.Timestamp('2023-03-20',tz=idx.tz))]
O=np.array([idx.get_loc(t) for t in monday.index]); start=int(np.searchsorted(idx[O],pd.Timestamp('2021-10-04',tz=idx.tz))); nO=len(O); times=idx[O]
D=np.load('fc_main.npz'); F=D['yh']; yt=D['yt']
def cq(s,alpha=A):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method='higher')
def wq(s,w,alpha=A):
    m=~np.isnan(s)&~np.isnan(w)&(w>0); s=s[m];w=w[m]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max()); j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else s[-1]
def hcc_q(Re,eh,w,tau):
    qh=np.zeros(24)
    for hr in range(24):
        mo=eh==hr; mp=(eh//6)==(hr//6); no=mo.sum(); npa=mp.sum()
        s=np.concatenate([Re[mo],Re[mp],Re]); wt=np.concatenate([w[mo],w[mp]*(tau/(no+tau)),w*(tau/(no+tau))*(tau/(npa+tau))])
        qh[hr]=wq(s,wt)
    return qh

def evaluate(tau=TAU,sigma=SIGMA_T,decay=DECAY,methods=('Const+ToD','Recency+ToD','ACI+ToD','HCC','HCC+temp'),want_rows=True):
    rows=[]; day=[]; aci={}
    for i in range(start,nO):
        o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); seas=season_of(times[i].month); hh=hodA[pos]; hb=hh//6
        ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hodA[cpos]//6
        ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]
        eage=np.repeat([(i-j) for j in ext],H); ew=np.exp(-eage/decay)
        Ttest=np.array([np.nanmean(temp[pos][hh==hr]) if (hh==hr).any() else np.nanmean(temp[pos]) for hr in range(24)])
        tsim=np.exp(-((temp[epos]-Ttest[eh])**2)/(2*sigma**2))
        for k in range(K):
            yh=F[i,k]; y=yt[i,k]
            if np.all(np.isnan(yh))or np.all(np.isnan(y)): continue
            Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
            ints={}
            if 'Const+ToD' in methods:
                lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
                for b in range(4):
                    q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); mb=hb==b
                    lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
                ints['Const+ToD']=(lo,hi)
            if 'Recency+ToD' in methods:
                lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
                for b in range(4):
                    mbe=(eh//6)==b; q=wq(Re[mbe],ew[mbe]) if mbe.sum()>10 else wq(Re,ew); mb=hb==b
                    lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
                ints['Recency+ToD']=(lo,hi)
            if 'ACI+ToD' in methods:
                lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
                for b in range(4):
                    al=aci.get((k,b),A); q=cq(Rc[cblk==b],al) if (cblk==b).sum()>10 else cq(Rc,al); mb=hb==b
                    lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
                ints['ACI+ToD']=(lo,hi)
            if 'HCC' in methods:
                qh=hcc_q(Re,eh,ew,tau); q0=qh[hh]; ints['HCC']=(np.maximum(yh[:n]-q0,0),yh[:n]+q0)
            if 'HCC+temp' in methods:
                qht=hcc_q(Re,eh,ew*tsim,tau); q0=qht[hh]; ints['HCC+temp']=(np.maximum(yh[:n]-q0,0),yh[:n]+q0)
                # joint-day using HCC+temp per-hour scale
                try:
                    dm=[]
                    for j in ext:
                        p2=np.arange(O[j],O[j]+H); rr=np.abs(yt[j,k]-F[j,k]); h2=hodA[p2]
                        for dd in range(7):
                            sl=slice(dd*24,dd*24+24)
                            if np.isfinite(rr[sl]).sum()==24: dm.append(np.nanmax(rr[sl]/np.clip(qht[h2[sl]],1e-6,None)))
                    gam=cq(np.array(dm)) if len(dm)>=20 else 1.0
                except Exception: gam=1.0
                ints['HCC+temp+joint']=(np.maximum(yh[:n]-gam*q0,0),yh[:n]+gam*q0)
            ok=np.isfinite(y[:n])
            for mn,(lo,hi) in ints.items():
                c=((y[:n]>=lo)&(y[:n]<=hi))
                if want_rows:
                    for t in range(n):
                        if ok[t]: rows.append((mn,seas,k,int(hh[t]),int(c[t]),float(hi[t]-lo[t])))
                if mn in ('Const+ToD','HCC+temp','HCC+temp+joint'):
                    for dd in range(min(7,n//24)):
                        sl=slice(dd*24,dd*24+24)
                        if ok[sl].sum()==24: day.append((mn,seas,int(c[sl].all())))
            # ACI update
            if 'ACI+ToD' in methods:
                loA,hiA=ints['ACI+ToD']; 
                for b in range(4):
                    mb=hb==b
                    if mb.sum()>0:
                        realized=((y[:n][mb]>=loA[mb])&(y[:n][mb]<=hiA[mb])).mean(); aci[(k,b)]=float(np.clip(aci.get((k,b),A)+0.03*(A-(1-realized)),0.01,0.30))
    return pd.DataFrame(rows,columns=['method','season','k','hour','cov','w']), pd.DataFrame(day,columns=['method','season','all24'])

print('[step5] main evaluation ...',flush=True)
R,DAY=evaluate()
order=['Const+ToD','Recency+ToD','ACI+ToD','HCC','HCC+temp']
def summ(R):
    out=[]
    for m in order:
        g=R[R.method==m]; 
        g2=g.copy(); g2['cell']=g2.k.astype(str)+'|'+g2.hour.astype(str)+'|'+g2.season; cc=g2.groupby('cell')['cov'].mean()
        sp=g[g.season=='spring']; spw=sp.groupby('k')['cov'].mean().min()
        out.append(dict(method=m,cov=round(g['cov'].mean(),3),width=round(g['w'].mean(),2),
                        spring=round(sp['cov'].mean(),3),spring_worst=round(spw,3),
                        cell_sd=round(cc.std(),3),cell_5th=round(cc.quantile(.05),3),frac_fail=round((cc<0.85).mean(),3)))
    return pd.DataFrame(out)
T=summ(R)
print('\n==== STEP 5: MAIN RESULTS (XGBoost, nominal 90%) ====')
print(T.to_string(index=False))
print('\n--- whole-day coverage ---')
for m in ['Const+ToD','HCC+temp','HCC+temp+joint']:
    g=DAY[DAY.method==m]; print(f'  {m:>16}: {g["all24"].mean():.3f}')
R.to_csv('step5_percell.csv',index=False); DAY.to_csv('step5_wholeday.csv',index=False); T.to_csv('step5_summary.csv',index=False)

print('\n[step5] sensitivity (HCC+temp): vary sigma_T and tau ...',flush=True)
sens=[]
for sg in [1.5,3.0,6.0,12.0]:
    Rr,_=evaluate(sigma=sg,methods=('HCC+temp',),want_rows=True); g=Rr[Rr.method=='HCC+temp'].copy()
    g['cell']=g.k.astype(str)+'|'+g.hour.astype(str)+'|'+g.season; cc=g.groupby('cell')['cov'].mean()
    sens.append(dict(param='sigma_T',value=sg,cov=round(g['cov'].mean(),3),width=round(g['w'].mean(),2),frac_fail=round((cc<0.85).mean(),3)))
for tu in [20.0,40.0,80.0]:
    Rr,_=evaluate(tau=tu,methods=('HCC+temp',),want_rows=True); g=Rr[Rr.method=='HCC+temp'].copy()
    g['cell']=g.k.astype(str)+'|'+g.hour.astype(str)+'|'+g.season; cc=g.groupby('cell')['cov'].mean()
    sens.append(dict(param='tau',value=tu,cov=round(g['cov'].mean(),3),width=round(g['w'].mean(),2),frac_fail=round((cc<0.85).mean(),3)))
S=pd.DataFrame(sens); print(S.to_string(index=False)); S.to_csv('step5_sensitivity.csv',index=False)

# ---- figures (plt.show, distinct colours) ----
cols=plt.cm.tab10(np.linspace(0,1,10))
# 1. coverage by season: Const+ToD vs HCC+temp
plt.figure(figsize=(7,4)); seas=['winter','spring','summer','autumn']; x=np.arange(4); wd=0.38
for mi,m in enumerate(['Const+ToD','HCC+temp']):
    vals=[R[(R.method==m)&(R.season==s)]['cov'].mean() for s in seas]
    plt.bar(x+(mi-0.5)*wd,vals,wd,label=m,color=cols[mi*3])
plt.axhline(0.9,color='r',ls='--',lw=1.2,label='nominal'); plt.ylim(0.8,0.95); plt.xticks(x,seas); plt.ylabel('coverage'); plt.title('Coverage by season'); plt.legend(fontsize=8); plt.tight_layout(); plt.show()
# 2. per-cell coverage distribution
plt.figure(figsize=(7,4))
for mi,m in enumerate(['Const+ToD','HCC+temp']):
    g=R[R.method==m].copy(); g['cell']=g.k.astype(str)+'|'+g.hour.astype(str)+'|'+g.season; cc=g.groupby('cell')['cov'].mean()
    plt.hist(cc,bins=30,alpha=0.6,label=m,color=cols[mi*3])
plt.axvline(0.9,color='r',ls='--',lw=1.2,label='nominal'); plt.axvline(0.85,color='k',ls=':',lw=1); plt.xlabel('per-cell coverage'); plt.ylabel('# cells'); plt.title('Conditional coverage across zone×hour×season cells'); plt.legend(fontsize=8); plt.tight_layout(); plt.show()
# 3. whole-day
plt.figure(figsize=(6,4)); wd_=['Const+ToD','HCC+temp','HCC+temp+joint']; v=[DAY[DAY.method==m]['all24'].mean() for m in wd_]
plt.bar(range(3),v,color=[cols[0],cols[3],cols[2]]); plt.axhline(0.9,color='r',ls='--',lw=1.2); plt.xticks(range(3),['Const+ToD','HCC+temp','HCC+temp\n+joint'],fontsize=8); plt.ylabel('fraction of days all-24 covered'); plt.title('Whole-day coverage'); plt.tight_layout(); plt.show()
# 4. sensitivity sigma_T
plt.figure(figsize=(6,4)); ss=S[S.param=='sigma_T']
plt.plot(ss['value'],ss['frac_fail'],'o-',color=cols[1],label='frac cells<0.85'); plt.plot(ss['value'],ss['cov'],'s--',color=cols[2],label='overall coverage')
plt.xlabel('temperature bandwidth sigma_T'); plt.title('Sensitivity to sigma_T'); plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('\n[step5] saved step5_summary.csv, step5_percell.csv, step5_wholeday.csv, step5_sensitivity.csv  -- DONE.')
