"""Independent descriptive audit REVIEW500_ARCH; reads published summaries only.
No primary architecture implementation imported. Real execution requires readiness gate.
"""
from pathlib import Path
import argparse,json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
PERIODS=('full','full_bez2022','extended','T2019')
GOALS=np.array([.292,.469,.678,.207,.293,.310])
HS=(1,5,22)

def read(path):return pd.read_csv(path,float_precision='round_trip')

def six(frame,measure):
    """Strict key extraction, never fill missing period/h from another series."""
    out=[]
    for p in ('full','T2019'):
        for h in HS:
            q=frame.loc[frame.period.eq(p)&frame.h.eq(h),measure]
            assert len(q)==1,(p,h,measure,len(q))
            v=float(q.iloc[0]);assert np.isfinite(v),(p,h,measure,v);out.append(v)
    return np.array(out)

def describe(v):
    v=np.asarray(v,dtype=float)
    finite=v[np.isfinite(v)]
    return dict(n=len(v),missing=int((~np.isfinite(v)).sum()),median=float(np.median(finite)) if len(finite) else np.nan,min=float(np.min(finite)) if len(finite) else np.nan,max=float(np.max(finite)) if len(finite) else np.nan)

def aggregate(vectors,baseline,positive_dm=None):
    vectors=np.asarray(vectors,float);baseline=np.asarray(baseline,float)
    assert vectors.ndim==2 and vectors.shape[1]==6 and baseline.shape==(6,)
    assert np.isfinite(vectors).all() and np.isfinite(baseline).all()
    targets=vectors<=GOALS;wins=vectors<baseline
    result=dict(n=len(vectors),full3=int(targets[:,:3].all(axis=1).sum()),test_h1=int(targets[:,3].sum()),test_h5=int(targets[:,4].sum()),test_h22=int(targets[:,5].sum()),all6=int(targets.all(axis=1).sum()),unique6=len({tuple(v) for v in np.round(vectors,12)}),better6=int(wins.all(axis=1).sum()),better_full3=int(wins[:,:3].all(axis=1).sum()),better_test3=int(wins[:,3:].all(axis=1).sum()))
    if positive_dm is not None:
        dm=np.asarray(positive_dm,bool);assert dm.shape==(len(vectors),3);result['dm3']=int(dm.all(axis=1).sum())
    return result

def collect_round(n):
    folder=ROOT/f'krug_{n}';rez=read(folder/'REZ.csv');err=read(folder/'RMSE_MAE.csv');dm=read(folder/'DM_BENCHMARKS.csv')
    rules=rez.pravilo.drop_duplicates().tolist();assert len(rules)==3,(n,rules)
    assert not rez.duplicated(['pravilo','period','h']).any()
    assert not err.duplicated(['pravilo','period','h']).any()
    # REZ may contain the additional bez2022 label only under its exact name.
    expected={(r,p,h) for r in rules for p in PERIODS for h in HS}
    for table in (rez,err):assert set(table[['pravilo','period','h']].itertuples(index=False,name=None))==expected,n
    records=[]
    for rule in rules:
        z=rez.loc[rez.pravilo.eq(rule)];e=err.loc[err.pravilo.eq(rule)];q=dm.loc[dm.pravilo.eq(rule)&dm.period.eq('full')&dm.benchmark.eq('harj')]
        assert set(q.h)==set(HS) and len(q)==3,(n,rule,'DM keys')
        assert np.isfinite(z.m17).all() and np.isfinite(e[['rmse','mae']]).all().all()
        assert np.isfinite(q[['mean_d','p2']]).all().all()
        records.append(dict(round=n,rule=rule,qlike=six(z,'m17'),rmse=six(e,'rmse'),mae=six(e,'mae'),dm=np.array([bool((q.loc[q.h.eq(h),'mean_d'].iloc[0]>0)and(q.loc[q.h.eq(h),'p2'].iloc[0]<.01)) for h in HS]),bez22=float(z.loc[z.period.eq('full_bez2022')&z.h.eq(22),'m17'].iloc[0])))
    return records,rez

def report_links(root,n):
    paths=sorted(list(root.glob('OTCHET*.md'))+list(root.glob('krug_*/OTCHET.md')))
    result=[]
    for path in paths:
        rel=str(path.relative_to(root));nums=[int(x) for x in re.findall(r'\d+',rel)]
        if n in nums or (len(nums)>=2 and nums[-2]<=n<=nums[-1]):result.append(rel)
    return result

def ledger_counts(attempts,openings,n):
    a=attempts.loc[attempts.krug.eq(n)];o=openings.loc[openings.krug.eq(n)]
    ans={'round':n,'attempts':len(a),'opening_rows':len(o),'missing_attempts':len(a)==0,'missing_openings':len(o)==0}
    for p in ('full','T2019'):
        t=o.loc[o.period.eq(p)]
        ans['numbers_'+p]=len(t)
        # One opening is each newly registered rule-period, all repeats retained;
        # actual cumulative pair deltas are authoritative, not unique-rule count.
        col='nakop_pary_'+p
        cumulative=pd.to_numeric(openings[col],errors='raise').to_numpy()
        increments=np.diff(np.r_[0,cumulative]);assert (increments>=0).all()
        ans['pairs_'+p]=int(increments[openings.krug.eq(n).to_numpy()].sum())
    return ans

def run():
    attempts=read(ROOT/'POPYTKI.csv');openings=read(ROOT/'OTKRYTIYA.csv')
    assert attempts.nomer.is_unique and openings.nomer.is_unique
    ledger=[]
    for n in range(1,501):
        row=ledger_counts(attempts,openings,n)
        candidates=report_links(ROOT,n)
        row['report_candidates']=';'.join(candidates);row['missing_report']=not bool(candidates);ledger.append(row)
    pd.DataFrame(ledger).to_csv(OUT/'REVIEW500_LEDGER_INDEPENDENT.csv',index=False)
    records=[];mismatches=[];long_rows=[]
    for n in range(150,501):
        rec,rez=collect_round(n);records.extend(rec)
        folder=ROOT/f'krug_{n}';err=read(folder/'RMSE_MAE.csv');dm=read(folder/'DM_BENCHMARKS.csv')
        for z in rez.itertuples():
            er=err.loc[err.pravilo.eq(z.pravilo)&err.period.eq(z.period)&err.h.eq(z.h)].iloc[0]
            dr=dm.loc[dm.pravilo.eq(z.pravilo)&dm.period.eq('full')&dm.h.eq(z.h)&dm.benchmark.eq('harj')]
            row=dict(n=n,pravilo=z.pravilo,period=z.period,h=z.h,m17=z.m17,rmse=er.rmse,mae=er.mae)
            row['ratio']=float(np.max(next(r['qlike'] for r in rec if r['rule']==z.pravilo)/GOALS))
            for col in ('dm','p2','p2_holm3_harj','p2_holm9'):row[col]=float(dr.iloc[0][col]) if z.period=='full' else np.nan
            long_rows.append(row)
        for z in rez.itertuples():
            if z.period not in ('full','T2019'):continue
            a=attempts.loc[attempts.krug.eq(n)&attempts.pravilo.eq(z.pravilo)&attempts.period.eq(z.period)&pd.to_numeric(attempts.gorizont,errors='coerce').eq(z.h)]
            # Final registered row, with earlier failures/repeats separately retained.
            if a.empty:mismatches.append(dict(round=n,rule=z.pravilo,period=z.period,h=z.h,status='missing'))
            elif abs(float(a.iloc[-1].m17)-float(z.m17))>1e-14:mismatches.append(dict(round=n,rule=z.pravilo,period=z.period,h=z.h,status='last_mismatch',published=z.m17,registered=a.iloc[-1].m17))
    pd.DataFrame(mismatches).to_csv(OUT/'REVIEW500_REGISTER_EXCEPTIONS_INDEPENDENT.csv',index=False)
    base=next(r for r in records if r['round']==152 and r['rule']=='H152_P22')
    flattened=[];aggregates=[]
    for rec in records:
        r={'round':rec['round'],'rule':rec['rule'],'max_goal_ratio':float(np.max(rec['qlike']/GOALS)),'full_h22_delta':rec['qlike'][2]-base['qlike'][2],'test_h22_delta':rec['qlike'][5]-base['qlike'][5],'bez22_h22_delta':rec['bez22']-base['bez22']}
        r['h22_improvement_same_sign']=int(np.sign(r['full_h22_delta'])==np.sign(r['bez22_h22_delta']))
        for metric in ('qlike','rmse','mae'):
            for i,value in enumerate(rec[metric]):r[f'{metric}_{i}']=value
        flattened.append(r)
    pd.DataFrame(flattened).to_csv(OUT/'REVIEW500_FORMULAS_INDEPENDENT.csv',index=False)
    for lo,hi in [(150,500)]+[(lo,min(lo+2,500)) for lo in range(150,501,3)]:
        subset=[r for r in records if lo<=r['round']<=hi]
        for metric in ('qlike','rmse','mae'):
            result=aggregate([r[metric] for r in subset],base[metric],[r['dm'] for r in subset] if metric=='qlike' else None)
            # Goal thresholds apply QLIKE only. Other measures get descriptive wins.
            if metric!='qlike':
                for key in ('full3','test_h1','test_h5','test_h22','all6'):result.pop(key)
            result.update(start=lo,end=hi,measure=metric);aggregates.append(result)
    pd.DataFrame(aggregates).to_csv(OUT/'REVIEW500_AGGREGATES_INDEPENDENT.csv',index=False)
    stats=[]
    f=pd.DataFrame(flattened)
    for col in f.columns:
        if col in ('round','rule'):continue
        stats.append(dict(indicator=col,**describe(f[col])))
    pd.DataFrame(stats).to_csv(OUT/'REVIEW500_DISTRIBUTIONS_INDEPENDENT.csv',index=False)
    joints=[]
    for lo in range(309,501,3):
        end=min(lo+2,500);path=ROOT/f'deep_{end}'/'JOINT.csv'
        row=dict(start=lo,end=end,missing=not path.exists())
        if path.exists():
            j=read(path);s=j.loc[j.k.eq(22)&j.period.eq('T2019')&j.h.eq(22)];assert len(s)==1
            row.update(s.iloc[0].to_dict())
        joints.append(row)
    pd.DataFrame(joints).to_csv(OUT/'REVIEW500_JOINT_INDEPENDENT.csv',index=False)
    compare_arch(records,base,pd.DataFrame(long_rows),pd.DataFrame(ledger),pd.DataFrame(joints))
    print('Independent published-summary reconstruction complete; no new model evaluations')
    print('formula_count',len(records),'register_exceptions',len(mismatches))

def equal_tables(expected,published,keys,label):
    assert not expected.duplicated(keys).any(),label
    assert not published.duplicated(keys).any(),label
    a=expected.set_index(keys).sort_index();b=published.set_index(keys).sort_index()
    assert a.index.equals(b.index),(label,'keys',len(a),len(b))
    for col in b:
        assert col in a,(label,'unknown column',col)
        if pd.api.types.is_numeric_dtype(b[col]):
            np.testing.assert_allclose(a[col].astype(float),b[col].astype(float),rtol=0,atol=1e-14,equal_nan=True,err_msg=f'{label}/{col}')
        else:
            assert a[col].fillna('').astype(str).equals(b[col].fillna('').astype(str)),(label,col)
    print('PASS published',label,len(a),'rows',len(b.columns),'columns')


def compare_arch(records,base,long,ledger,joint):
    arch=ROOT/'review_500/arch'
    long.to_csv(OUT/'REVIEW500_LONG_INDEPENDENT.csv',index=False)
    equal_tables(long,read(arch/'long.csv'),['n','pravilo','period','h'],'long')
    inv=read(arch/'inventory.csv');assert list(inv.n)==list(range(1,501))
    l=ledger.set_index('round')
    for row in inv.itertuples():
        own=l.loc[row.n];assert row.attempts==own.attempts and row.full==own.numbers_full and row.T2019==own.numbers_T2019,(row.n,'inventory counts')
        if pd.notna(row.report) and str(row.report):
            path=Path(row.report)
            candidates=[path,ROOT/path,ROOT.parents[2]/path]
            assert any(q.exists() for q in candidates),(row.n,'report link',row.report)
        else:assert bool(own.missing_report),(row.n,'unreported report')
    print('PASS published inventory 500 rounds, links and both opening counts')
    groups=[]
    for lo,hi in [(150,500)]+[(lo,min(lo+2,500)) for lo in range(150,501,3)]:
        r=[x for x in records if lo<=x['round']<=hi];ql=np.array([x['qlike'] for x in r]);dm=np.array([x['dm'] for x in r]);a=aggregate(ql,base['qlike'],dm)
        full=ql[:,2]<base['qlike'][2];ex=np.array([x['bez22'] for x in r])<base['bez22']
        g=dict(first=lo,last=hi,count=len(r),unique=a['unique6'],full3=a['full3'],t1=a['test_h1'],t5=a['test_h5'],t22=a['test_h22'],six=a['all6'],dm3=a['dm3'],delta22=float(np.median(ql[:,5]-base['qlike'][5])),better_both=int((full&ex).sum()),better_only_full=int((full&~ex).sum()),better_only_ex=int((~full&ex).sum()),better_neither=int((~full&~ex).sum()))
        for name,metric in [('m17','qlike'),('rmse','rmse'),('mae','mae')]:
            win=np.array([x[metric] for x in r])<base[metric]
            for label,idx in [('full',slice(0,3)),('T2019',slice(3,6)),('six',slice(0,6))]:g[name+'_'+label]=int(win[:,idx].all(axis=1).sum())
        groups.append(g)
    g=pd.DataFrame(groups);g.to_csv(OUT/'REVIEW500_GROUPS_INDEPENDENT.csv',index=False);equal_tables(g,read(arch/'groups.csv'),['first','last'],'groups')
    ranges=[]
    for p in PERIODS:
        for h in HS:
            v=long.loc[long.period.eq(p)&long.h.eq(h),'m17']
            d=describe(v);ranges.append(dict(metric=f'{p}_{h}',min=d['min'],median=d['median'],max=d['max']))
    ratio=np.array([np.max(r['qlike']/GOALS) for r in records]);d=describe(ratio);ranges.append(dict(metric='ratio',min=d['min'],median=d['median'],max=d['max']))
    ranges=pd.DataFrame(ranges);ranges.to_csv(OUT/'REVIEW500_RANGES_INDEPENDENT.csv',index=False);equal_tables(ranges,read(arch/'ranges.csv'),['metric'],'ranges')
    js=[]
    for row in joint.to_dict('records'):
        js.append(dict(n=row['end'],**{c:row.get(c,np.nan) for c in ('oracle','c12','c13','c23')}))
    j=pd.DataFrame(js);med=dict(n=0,**{c:float(j[c].median()) for c in ('oracle','c12','c13','c23')});j=pd.concat([j,pd.DataFrame([med])],ignore_index=True)
    j.to_csv(OUT/'REVIEW500_JOINT_CONTRACT_INDEPENDENT.csv',index=False);equal_tables(j,read(arch/'joint.csv'),['n'],'joint')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all-ready',action='store_true');args=p.parse_args()
    if not args.all_ready:raise SystemExit('Explicit root readiness required: 500R, registries, report and tables')
    run()
