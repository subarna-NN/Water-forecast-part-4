# =====================================================================
# STEP 7 - SIGNIFICANCE on the MAIN (water) result.
# =====================================================================
import os,sys,subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=40.0; DECAY=6.0; SIGMA_T=3.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> run make_fc_main.py first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; names=list(Y.columns)
hodA=idx.hour.values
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
def iscore(y,lo,hi,alpha=A):   # Winkler / interval score (lower=better)
    s=hi-lo
    s=s+np.where(y<lo,(2.0/alpha)*(lo-y),0.0)+np.where(y>hi,(2.0/alpha)*(y-hi),0.0)
    return s

METH=['Const+ToD','Recency+ToD','ACI+ToD','HCC+temp']
rows=[]       # per point: method, origin i, zone k, block, covered, width, score
dayrows=[]    # per day: method, origin i, all24 covered
print('[step7] evaluating methods over weekly origins ...',flush=True)
aci={}
for i in range(start,nO):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; hb=hh//6; seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hodA[cpos]//6
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]
    eage=np.repeat([(i-j) for j in ext],H); ew=np.exp(-eage/DECAY)
    Ttest=np.array([np.nanmean(temp[pos][hh==hr]) if (hh==hr).any() else np.nanmean(temp[pos]) for hr in range(24)])
    tsim=np.exp(-((temp[epos]-Ttest[eh])**2)/(2*SIGMA_T**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        ints={}
        lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); mb=hb==b
            lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
        ints['Const+ToD']=(lo,hi)
        lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
        for b in range(4):
            mbe=(eh//6)==b; q=wq(Re[mbe],ew[mbe]) if mbe.sum()>10 else wq(Re,ew); mb=hb==b
            lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
        ints['Recency+ToD']=(lo,hi)
        lo=yh[:n].astype(float).copy(); hi=yh[:n].astype(float).copy()
        for b in range(4):
            al=aci.get((k,b),A); q=cq(Rc[cblk==b],al) if (cblk==b).sum()>10 else cq(Rc,al); mb=hb==b
            lo[mb]=np.maximum(yh[:n][mb]-q,0); hi[mb]=yh[:n][mb]+q
        ints['ACI+ToD']=(lo,hi)
        qht=hcc_q(Re,eh,ew*tsim,TAU); q0=qht[hh]; ints['HCC+temp']=(np.maximum(yh[:n]-q0,0),yh[:n]+q0)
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
        ok=np.isfinite(y[:n]); yk=y[:n]
        for mn,(lo,hi) in ints.items():
            c=((yk>=lo)&(yk<=hi)); sc=iscore(yk,lo,hi)
            if mn in METH:
                for t in range(n):
                    if ok[t]: rows.append((mn,i,k,int(hh[t]),seas,int(c[t]),float(hi[t]-lo[t]),float(sc[t])))
            if mn in ('Const+ToD','HCC+temp','HCC+temp+joint'):
                for dd in range(min(7,n//24)):
                    sl=slice(dd*24,dd*24+24)
                    if ok[sl].sum()==24: dayrows.append((mn,i,int(c[sl].all())))
        loA,hiA=ints['ACI+ToD']
        for b in range(4):
            mb=hb==b
            if mb.sum()>0:
                rz=((yk[mb]>=loA[mb])&(yk[mb]<=hiA[mb])).mean(); aci[(k,b)]=float(np.clip(aci.get((k,b),A)+0.03*(A-(1-rz)),0.01,0.30))
    if i%10==0: print('[step7]',i,nO,flush=True)

R=pd.DataFrame(rows,columns=['method','i','k','hour','season','cov','w','score'])
R['block']=R['hour']//6
DAY=pd.DataFrame(dayrows,columns=['method','i','all24'])
origins=np.sort(R['i'].unique()); M=len(origins)

# per-origin metrics: mean Winkler score, and conditional UNDER-coverage
# error (UCE) = mean over (zone,6h-block) cells of max(0, 0.90 - coverage).
# One-sided: it measures the failure the method targets (under-coverage in
# hard cells); over-coverage is a width cost, already seen in Winkler/width.
TGT=1-A
def per_origin(method):
    g=R[R.method==method]
    sc=g.groupby('i')['score'].mean().reindex(origins).values
    grp=g.groupby(['i','k','block'])['cov'].mean().reset_index()
    uce=grp.assign(e=np.maximum(TGT-grp['cov'],0.0)).groupby('i')['e'].mean().reindex(origins).values
    return sc,uce
PO={m:per_origin(m) for m in METH}

# per-zone aggregate (for "DMAs won")
def per_zone(method,col):
    g=R[R.method==method]
    if col=='score': return g.groupby('k')['score'].mean()
    grp=g.groupby(['k','block'])['cov'].mean().reset_index(); return grp.assign(e=np.maximum(TGT-grp['cov'],0.0)).groupby('k')['e'].mean()

def block_boot(base,hcc,L=4,B=4000,seed=0):   # % improvement = 100*(base-hcc)/base, moving-block over origins
    rng=np.random.default_rng(seed); M=len(base); nb=int(np.ceil(M/L)); stats=[]
    starts_all=np.arange(0,M-L+1)
    for _ in range(B):
        st=rng.choice(starts_all,size=nb,replace=True); idxb=np.concatenate([np.arange(s,s+L) for s in st])[:M]
        b=base[idxb]; h=hcc[idxb]; mb=b.mean()
        stats.append(100.0*(mb-h.mean())/mb if mb>0 else np.nan)
    stats=np.array(stats); return np.nanpercentile(stats,2.5),np.nanpercentile(stats,97.5)

print('\n==== STEP 7: SIGNIFICANCE OF HCC+temp vs BASELINES (water, %d weekly origins) ====' % M)
agg=[]
for m in METH:
    sc,cce=PO[m]; g=R[R.method==m]
    agg.append(dict(method=m,coverage=round(g['cov'].mean(),3),width=round(g['w'].mean(),2),
                    Winkler=round(np.nanmean(sc),2),UCE=round(np.nanmean(cce),4)))
AG=pd.DataFrame(agg); print(AG.to_string(index=False))

hs,hc=PO['HCC+temp']
baselines=[b for b in METH if b!='HCC+temp']
best=min(baselines,key=lambda b:np.nanmean(PO[b][0]))   # strongest baseline by Winkler
print(f"\nstrongest baseline by Winkler score: {best}")
sig=[]
for b in baselines:
    bs,bc=PO[b]
    mW=~np.isnan(bs)&~np.isnan(hs); mC=~np.isnan(bc)&~np.isnan(hc)
    # Winkler: lower better -> test base-hcc > 0
    dW=bs[mW]-hs[mW]; pW=wilcoxon(dW,alternative='greater').pvalue if np.any(dW!=0) else 1.0
    impW=100*(bs[mW].mean()-hs[mW].mean())/bs[mW].mean(); loW,hiW=block_boot(bs[mW],hs[mW])
    # UCE: lower better
    dC=bc[mC]-hc[mC]; pC=wilcoxon(dC,alternative='greater').pvalue if np.any(dC!=0) else 1.0
    impC=100*(bc[mC].mean()-hc[mC].mean())/bc[mC].mean(); loC,hiC=block_boot(bc[mC],hc[mC])
    zW=per_zone('HCC+temp','score'); zWb=per_zone(b,'score'); wonW=int((zW<zWb).sum())
    zC=per_zone('HCC+temp','cce'); zCb=per_zone(b,'cce'); wonC=int((zC<zCb).sum())
    sig.append(dict(baseline=b,
        Winkler_impr_pct=round(impW,1),Winkler_CI=f"[{loW:.1f},{hiW:.1f}]",Winkler_p=f"{pW:.2e}",DMAs_won_W=f"{wonW}/{K}",
        UCE_impr_pct=round(impC,1),UCE_CI=f"[{loC:.1f},{hiC:.1f}]",UCE_p=f"{pC:.2e}",DMAs_won_C=f"{wonC}/{K}"))
SIG=pd.DataFrame(sig)
print('\n--- interval (Winkler) score: HCC+temp improvement ---')
print(SIG[['baseline','Winkler_impr_pct','Winkler_CI','Winkler_p','DMAs_won_W']].to_string(index=False))
print('\n--- conditional under-coverage error (UCE): HCC+temp improvement ---')
print(SIG[['baseline','UCE_impr_pct','UCE_CI','UCE_p','DMAs_won_C']].to_string(index=False))

# ---- direct bootstrap on the HEADLINE metric: failing-cell fraction ----
# cells = (zone,hour,season); a cell "fails" if coverage < 0.85. We
# block-bootstrap the weekly origins and, on each resample, recompute the
# fraction of failing cells for each method -> 95% CI on the reduction.
print('\n==== headline metric: fraction of (zone x hour x season) cells with coverage < 0.85 ====')
Ri={m:R[R.method==m] for m in METH}
def frac_fail(method,oset):
    g=Ri[method]; g=g[g['i'].isin(oset)]
    cc=g.groupby(['k','hour','season'])['cov'].mean()
    return float((cc<0.85).mean())
ff_point={m:frac_fail(m,set(origins)) for m in METH}
print('point estimates: '+'  '.join(f"{m}={ff_point[m]:.3f}" for m in METH))
rng=np.random.default_rng(7); L=4; nb=int(np.ceil(M/L)); st_all=np.arange(0,M-L+1)
B=2000; boot={m:[] for m in METH}; dred={b:[] for b in baselines}
for _ in range(B):
    st=rng.choice(st_all,size=nb,replace=True); ob=origins[np.concatenate([np.arange(s,s+L) for s in st])[:M]]
    oset=set(ob.tolist())
    ffm={m:frac_fail(m,oset) for m in METH}
    for m in METH: boot[m].append(ffm[m])
    for b in baselines: dred[b].append(ffm[b]-ffm['HCC+temp'])   # reduction in failing-cell fraction (pp)
ff_rows=[]
for b in baselines:
    d=np.array(dred[b])*100; lo,hi=np.percentile(d,[2.5,97.5])
    ff_rows.append(dict(baseline=b,base_fail=round(ff_point[b],3),hcc_fail=round(ff_point['HCC+temp'],3),
        reduction_pp=round((ff_point[b]-ff_point['HCC+temp'])*100,1),CI_pp=f"[{lo:.1f},{hi:.1f}]",
        sig=('yes' if lo>0 else 'no')))
FF=pd.DataFrame(ff_rows); print(FF.to_string(index=False)); FF.to_csv('sig_failcells.csv',index=False)
print("(reduction in percentage points of failing cells; CI excludes 0 => significant)")

# whole-day joint: paired per-origin all-24 coverage, Const+ToD vs HCC+temp+joint
wd_b=DAY[DAY.method=='Const+ToD'].groupby('i')['all24'].mean().reindex(origins)
wd_j=DAY[DAY.method=='HCC+temp+joint'].groupby('i')['all24'].mean().reindex(origins)
mwd=~(wd_b.isna()|wd_j.isna())
try: pJ=wilcoxon(wd_j[mwd]-wd_b[mwd],alternative='greater').pvalue
except Exception: pJ=float('nan')
print(f"\n--- whole-day joint: all-24 coverage {wd_b[mwd].mean():.3f} -> {wd_j[mwd].mean():.3f} (per-week Wilcoxon p={pJ:.2e}) ---")

AG.to_csv('sig_summary.csv',index=False); SIG.to_csv('sig_tests.csv',index=False)
po=pd.DataFrame({'origin':origins});
for m in METH: po[m+'_Winkler']=PO[m][0]; po[m+'_UCE']=PO[m][1]
po.to_csv('sig_perorigin.csv',index=False)
print('[step7] saved sig_summary.csv, sig_tests.csv, sig_perorigin.csv')

# ---- figures (plt.show, distinct colours) ----
cols=plt.cm.tab10(np.linspace(0,1,10))
# 1. bootstrap distribution of Winkler %improvement vs strongest baseline
bs,_=PO[best]; mW=~np.isnan(bs)&~np.isnan(hs); rng=np.random.default_rng(1)
Marr=len(bs[mW]); L=4; nb=int(np.ceil(Marr/L)); st_all=np.arange(0,Marr-L+1); dist=[]
b_=bs[mW]; h_=hs[mW]
for _ in range(4000):
    st=rng.choice(st_all,size=nb,replace=True); ib=np.concatenate([np.arange(s,s+L) for s in st])[:Marr]
    mb=b_[ib].mean(); dist.append(100*(mb-h_[ib].mean())/mb)
plt.figure(figsize=(7,4)); plt.hist(dist,bins=40,color=cols[0],alpha=0.8)
plt.axvline(0,color='k',ls='-',lw=1); ci=np.percentile(dist,[2.5,97.5])
plt.axvline(ci[0],color=cols[3],ls='--',lw=1.4); plt.axvline(ci[1],color=cols[3],ls='--',lw=1.4,label='95% CI')
plt.xlabel(f'Winkler-score improvement over {best} (%)'); plt.ylabel('bootstrap resamples')
plt.title('Block-bootstrap: HCC+temp interval-score improvement'); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig('sig_fig1_bootstrap.png',dpi=150,bbox_inches='tight'); plt.show()
# 2. per-DMA % improvement in Winkler vs strongest baseline
zW=per_zone('HCC+temp','score'); zWb=per_zone(best,'score'); imp=100*(zWb-zW)/zWb; imp=imp.reindex(range(K))
plt.figure(figsize=(7,4)); barcol=[cols[2] if v>0 else cols[3] for v in imp.values]
plt.bar(range(K),imp.values,color=barcol); plt.axhline(0,color='k',lw=1)
plt.xticks(range(K),[names[j] for j in range(K)],rotation=45,ha='right',fontsize=7)
plt.ylabel('Winkler improvement (%)'); plt.title(f'Per-DMA interval-score improvement over {best}'); plt.tight_layout(); plt.savefig('sig_fig2_perdma.png',dpi=150,bbox_inches='tight'); plt.show()
# 3. per-week UCE trajectory: strongest baseline vs HCC+temp
_,cb=PO[best]; _,ch=PO['HCC+temp']
plt.figure(figsize=(8,4)); plt.plot(origins,cb,'-o',ms=3,color=cols[3],label=best); plt.plot(origins,ch,'-o',ms=3,color=cols[2],label='HCC+temp')
plt.xlabel('weekly origin index'); plt.ylabel('conditional under-coverage error'); plt.title('Per-week conditional under-coverage error (lower=better)')
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig('sig_fig3_cce_trajectory.png',dpi=150,bbox_inches='tight'); plt.show()
print('[step7] DONE.')
