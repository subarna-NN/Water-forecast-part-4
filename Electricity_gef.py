# =====================================================================
# STEP 6 - GENERALITY: run the diagnostics + HCC method on GEFCom2012
#   electricity load (20 zones). 
# =====================================================================
import os,sys,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from gef_load import load_gef
A=0.10;H=168;CALW=8;EXTW=24;TAU=40.0;DECAY=6.0;SIGMA_T=5.0   # sigma_T larger: GEF temp in degF, wider range
if not os.path.exists('fc_gef.npz'): sys.exit('fc_gef.npz not found -> run gef_make_fc.py first.')
L,Tsys,hol,idx=load_gef(); Yv=L.values.astype(float); K=Yv.shape[1]; names=[f'Z{c}' for c in L.columns]
hodA=idx.hour.values; dw=idx.dayofweek.values; temp=Tsys.values.astype(float)
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
D=np.load('fc_gef.npz'); O=D['origins']; F=D['yh']; yt=D['yt']; q05_=D['q05']; q95_=D['q95']
times=idx[O]; start=int(np.searchsorted(times,pd.Timestamp('2005-07-04')))
def cq(s,alpha=A):
    s=s[~np.isnan(s)];n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method='higher')
def wq(s,w):
    m=~np.isnan(s)&~np.isnan(w)&(w>0);s=s[m];w=w[m]
    if len(s)==0:return np.nan
    o=np.argsort(s);s=s[o];w=w[o];cw=np.cumsum(w)/(w.sum()+w.max());j=np.searchsorted(cw,1-A);return s[j] if j<len(s) else s[-1]
def hccq(Re,eh,w,tau):
    qh=np.zeros(24)
    for hr in range(24):
        mo=eh==hr;mp=(eh//6)==(hr//6);no=mo.sum();npa=mp.sum()
        s=np.concatenate([Re[mo],Re[mp],Re]);wt=np.concatenate([w[mo],w[mp]*(tau/(no+tau)),w*(tau/(no+tau))*(tau/(npa+tau))]);qh[hr]=wq(s,wt)
    return qh
order=['Const+ToD','Recency+ToD','ACI+ToD','HCC','HCC+temp']
rows=[];day=[];aci={};mrows=[]   # mrows: per-point (y,yh,halfwidth) for HCC+temp -> matched-coverage check
for i in range(start,len(O)):
    o=O[i];pos=np.arange(o,min(o+H,len(idx)));n=len(pos);seas=season_of(times[i].month);hh=hodA[pos];hb=hh//6
    ci=list(range(i-CALW,i));cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]);cblk=hodA[cpos]//6
    ext=list(range(max(0,i-EXTW),i));epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]);eh=hodA[epos]
    eage=np.repeat([(i-j) for j in ext],H);ew=np.exp(-eage/DECAY)
    Ttest=np.array([np.nanmean(temp[pos][hh==hr]) if (hh==hr).any() else np.nanmean(temp[pos]) for hr in range(24)])
    tsim=np.exp(-((temp[epos]-Ttest[eh])**2)/(2*SIGMA_T**2))
    for k in range(K):
        yh=F[i,k];y=yt[i,k]
        if np.all(np.isnan(yh))or np.all(np.isnan(y)):continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel());Re=np.abs((yt[ext,k]-F[ext,k]).ravel());ints={}
        lo=yh[:n].astype(float).copy();hi=yh[:n].astype(float).copy()
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc);mb=hb==b;lo[mb]=np.maximum(yh[:n][mb]-q,0);hi[mb]=yh[:n][mb]+q
        ints['Const+ToD']=(lo,hi)
        lo=yh[:n].astype(float).copy();hi=yh[:n].astype(float).copy()
        for b in range(4):
            mbe=(eh//6)==b;q=wq(Re[mbe],ew[mbe]) if mbe.sum()>10 else wq(Re,ew);mb=hb==b;lo[mb]=np.maximum(yh[:n][mb]-q,0);hi[mb]=yh[:n][mb]+q
        ints['Recency+ToD']=(lo,hi)
        lo=yh[:n].astype(float).copy();hi=yh[:n].astype(float).copy()
        for b in range(4):
            al=aci.get((k,b),A);q=cq(Rc[cblk==b],al) if (cblk==b).sum()>10 else cq(Rc,al);mb=hb==b;lo[mb]=np.maximum(yh[:n][mb]-q,0);hi[mb]=yh[:n][mb]+q
        ints['ACI+ToD']=(lo,hi)
        qh=hccq(Re,eh,ew,TAU);q0=qh[hh];ints['HCC']=(np.maximum(yh[:n]-q0,0),yh[:n]+q0)
        qht=hccq(Re,eh,ew*tsim,TAU);q0=qht[hh];ints['HCC+temp']=(np.maximum(yh[:n]-q0,0),yh[:n]+q0)
        try:
            dm=[]
            for j in ext:
                p2=np.arange(O[j],O[j]+H);rr=np.abs(yt[j,k]-F[j,k]);h2=hodA[p2]
                for dd in range(7):
                    sl=slice(dd*24,dd*24+24)
                    if np.isfinite(rr[sl]).sum()==24:dm.append(np.nanmax(rr[sl]/np.clip(qht[h2[sl]],1e-6,None)))
            gam=cq(np.array(dm)) if len(dm)>=20 else 1.0
        except Exception:gam=1.0
        ints['HCC+temp+joint']=(np.maximum(yh[:n]-gam*q0,0),yh[:n]+gam*q0)
        ok=np.isfinite(y[:n])
        q0H=qht[hh]   # HCC+temp half-width per point (unchanged by joint)
        for t in range(n):
            if ok[t]:mrows.append((seas,k,int(hh[t]),float(y[t]),float(yh[t]),float(q0H[t])))
        for mn,(lo,hi) in ints.items():
            c=((y[:n]>=lo)&(y[:n]<=hi))
            if mn in order:
                for t in range(n):
                    if ok[t]:rows.append((mn,seas,k,int(hh[t]),int(c[t]),float(hi[t]-lo[t])))
            if mn in('Const+ToD','HCC+temp','HCC+temp+joint'):
                for dd in range(min(7,n//24)):
                    sl=slice(dd*24,dd*24+24)
                    if ok[sl].sum()==24:day.append((mn,int(c[sl].all())))
        loA,hiA=ints['ACI+ToD']
        for b in range(4):
            mb=hb==b
            if mb.sum()>0:
                rz=((y[:n][mb]>=loA[mb])&(y[:n][mb]<=hiA[mb])).mean();aci[(k,b)]=float(np.clip(aci.get((k,b),A)+0.03*(A-(1-rz)),0.01,0.30))
    if i%20==0:print('[gef]',i,len(O),flush=True)
R=pd.DataFrame(rows,columns=['method','season','k','hour','cov','w']);DAY=pd.DataFrame(day,columns=['method','all24'])
out=[]
for m in order:
    g=R[R.method==m];g2=g.copy();g2['cell']=g2.k.astype(str)+'|'+g2.hour.astype(str)+'|'+g2.season;cc=g2.groupby('cell')['cov'].mean()
    sp=g[g.season=='spring']
    out.append(dict(method=m,cov=round(g['cov'].mean(),3),width=round(g['w'].mean(),1),spring=round(sp['cov'].mean(),3),
        spring_worst=round(sp.groupby('k')['cov'].mean().min(),3),cell_sd=round(cc.std(),3),frac_fail=round((cc<0.85).mean(),3)))
T=pd.DataFrame(out)
print('\n==== STEP 6: GEFCom2012 electricity (20 zones) - generality ====')
print(T.to_string(index=False))
print('\nwhole-day coverage:  '+'  '.join(f"{m}={DAY[DAY.method==m]['all24'].mean():.3f}" for m in ['Const+ToD','HCC+temp','HCC+temp+joint']))
R.to_csv('gef_percell.csv',index=False);T.to_csv('gef_summary.csv',index=False)

# ---- matched-coverage / matched-width validity check ----------------
# Scale HCC+temp intervals by a scalar f and re-measure. If, at the
# SAME marginal coverage (or SAME width) as the baseline, HCC+temp still
# has far fewer failing cells, the conditional gain is real (not just
# wider intervals). This is the honest rebuttal to the width objection.
try:
    M=pd.DataFrame(mrows,columns=['season','k','hour','y','yh','q0'])
    M['cell']=M.k.astype(str)+'|'+M.hour.astype(str)+'|'+M.season
    yv=M.y.values;yhv=M.yh.values;qv=M.q0.values;cellv=M.cell.values
    base=T[T.method=='Const+ToD'].iloc[0];bc=float(base['cov']);bw=float(base['width']);bff=float(base['frac_fail'])
    def eval_f(f):
        lo=np.maximum(yhv-f*qv,0);hi=yhv+f*qv;c=((yv>=lo)&(yv<=hi)).astype(float)
        cc=pd.Series(c).groupby(cellv).mean();width=float((hi-lo).mean())
        return float(c.mean()),float((cc<0.85).mean()),width
    lo_,hi_=0.05,4.0                       # bisection: find f giving marginal cov == baseline cov
    for _ in range(50):
        mid=(lo_+hi_)/2
        if eval_f(mid)[0]<bc:lo_=mid
        else:hi_=mid
    fcov=(lo_+hi_)/2;c1,ff1,w1=eval_f(fcov)
    fw=bw/(2*qv.mean());c2,ff2,w2=eval_f(fw)   # f giving mean width ~ baseline width
    print('\n---- matched validity check (HCC+temp scaled by a scalar f) ----')
    print(f"baseline Const+ToD         : cov={bc:.3f}  width={bw:8.0f}  frac_fail={bff:.3f}")
    print(f"HCC+temp @ matched COVERAGE: cov={c1:.3f}  width={w1:8.0f}  frac_fail={ff1:.3f}   (f={fcov:.2f})")
    print(f"HCC+temp @ matched WIDTH   : cov={c2:.3f}  width={w2:8.0f}  frac_fail={ff2:.3f}   (f={fw:.2f})")
    print(f"=> at equal coverage, failing cells {bff:.3f} -> {ff1:.3f} ; at equal width, coverage {bc:.3f} -> {c2:.3f}")
    pd.DataFrame([dict(setting='baseline',cov=bc,width=bw,frac_fail=bff),
                  dict(setting='HCC+temp@matched_cov',cov=c1,width=w1,frac_fail=ff1),
                  dict(setting='HCC+temp@matched_width',cov=c2,width=w2,frac_fail=ff2)]).to_csv('gef_matched.csv',index=False)
    print('[gef] saved gef_matched.csv')
except Exception as e:
    print('[gef] matched check skipped:',e)
print('[gef] saved gef_summary.csv, gef_percell.csv')
