"""K592 independent early tests, with no reads of evaluation data."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_589';KEY=['branch','block','h','k']
COEFF=['cut','h','ticker','k','model']

def read(file):
    if file==OUT/'diagnostics.csv' and (OUT/'diagnostics_source_max.csv').exists():file=OUT/'diagnostics_source_max.csv'
    return pd.read_csv(file,float_precision='round_trip')

def criteria(table,diag,parts,transfer,support):
    ref=read(ROOT/'proverka/early_587/validation.csv').set_index(KEY).sort_index()
    v=table.set_index(KEY).sort_index();pd.testing.assert_index_equal(v.index,ref.index)
    t=transfer.set_index(KEY).sort_index();pd.testing.assert_index_equal(t.index,v.index)
    extra=t.new5.lt(t.a5)&t.p5.lt(t.t5)&t.new22.lt(t.a22)&t.p22.lt(t.t22)&t.worst.lt(0)
    old=read(ROOT/'proverka/early_588_repeat/validation.csv').set_index(KEY).sort_index()
    oldt=read(ROOT/'proverka/early_588_repeat/transfer.csv').set_index(KEY).sort_index()
    extra &= v.model.lt(old.model)&t.new5.lt(oldt.new5)&t.new22.lt(oldt.new22)
    winners=extra&v.model.lt(v.control)&v.model.lt(v.v0)&v.model.lt(v.diagonal)&v.model.lt(v.unbounded)&v.model.lt(ref.model)
    parts=parts.set_index(['branch','h','rule'])
    rows=[]
    for h in (1,5,22):
        for k in (5,22,63):
            rec=dict(h=h,k=k,passed=True)
            for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
                w=winners.xs((branch,h,k),level=['branch','h','k'])
                d=diag[(diag.branch==branch)&(diag.h==h)&(diag.k==k)]
                assert d.ticker.nunique()==len(d)==17
                q=int(w.loc[w.index.str.contains('Q')].sum())
                pers=parts.loc[(branch,h,f'P{k}'),'personal']<parts.loc[(branch,h,'I'),'personal']
                cnt=lambda c:int((d[c]>0).sum())
                active=int(support[(support.branch==branch)&(support.h==h)&(support.k==k)].changed_r.gt(0).sum())
                rec.update({branch+'_'+name:val for name,val in dict(annual=w.loc[year],quarters=q,personal=pers,changed_v=cnt('changed_v'),changed_t=cnt('changed_t'),positive=cnt('sign'),active_m=active).items()})
                rec['passed']&=bool(w.loc[year] and q>=needed and pers and cnt("changed_v")>=9 and cnt("sign")>=9 and active>=9)
            rows.append(rec)
    return pd.DataFrame(rows)

def own():
    output=criteria(*[read(OUT/(file+'.csv')) for file in ('validation','diagnostics','decomposition','transfer','support')])
    print(output.to_string(index=False),flush=True)
    file=ROOT/'proverka/ADMISSION_589.csv'
    if file.exists():pd.testing.assert_frame_equal(output,read(file))
    else:output.to_csv(file,index=False)
    return output

def compare(name,cols):
    a=read(OUT/f'{name}.csv').set_index(cols).sort_index()
    b=read(ROOT/f'early_589/{name}.csv').set_index(cols).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    assert not set(b)-set(a)
    err=0
    for c in b:
        x=a[c].to_numpy();y=b[c].to_numpy()
        if pd.api.types.is_integer_dtype(y) or c=='sign':np.testing.assert_array_equal(x,y)
        else:
            np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-14)
            finite=np.isfinite(x)&np.isfinite(y)
            if finite.any():err=max(err,float(abs(x[finite]-y[finite]).max()))
    print('PASS',name,len(b),err,flush=True)

def coef(file):
    a=read(file)
    if file.parent!=OUT:a=pd.concat([a,read(OUT/"coef.csv")],ignore_index=True)
    b=read(ROOT/('early_589' if file.parent==OUT else 'deep_589')/'COEF.csv').set_index(COEFF).sort_index()
    assert b.index.is_unique
    cols=['prior','c','d']+[f'b{j}' for j in range(17)]
    assert not a.drop_duplicates(COEFF+cols).duplicated(COEFF).any()
    a=a.drop_duplicates(COEFF).set_index(COEFF).sort_index()
    assert not b.loc[~b.active].eligible.ge(22).any()
    b=b.loc[b.active];pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a.n,b.n);np.testing.assert_array_equal(a.available,b.eligible)
    largest=0.;fail=[]
    for c in cols:
        x,y=a[c].to_numpy(),b[c].to_numpy()
        np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
        for i in np.flatnonzero(abs(x-y)>1e-14+1e-12*abs(y)):
            fail.append(dict(zip(COEFF,a.index[i]),column=c,own=x[i],reported=y[i],delta=abs(x[i]-y[i]),limit=1e-14+1e-12*abs(y[i])))
        if np.isfinite(x).any():largest=max(largest,np.nanmax(abs(x-y)))
    print('COEF',len(a),b.index.get_level_values('cut').nunique(),'max component',largest,'strict exceedances',len(fail),'own max residual',a.residual.max(),flush=True)
    if fail:
        pd.DataFrame(fail).to_csv(file.parent/'COEF_EXCEED_589.csv',index=False,mode='x')
        raise AssertionError('component tolerance')
if __name__=='__main__':
    out=own()
    for name in ['validation','unbounded']:compare(name,KEY)
    compare('decomposition',['branch','h','rule'])
    compare('diagnostics',['branch','h','ticker','k'])
    compare('transfer',KEY)
    compare('support',['branch','h','k','ticker'])
    a=read(OUT/'CROSS.csv');a.anchor=a.anchor.str.replace('A','',regex=False).astype(int)
    b=read(ROOT/'early_589/CROSS.csv');keys=['branch','block','h','k','method','anchor']
    a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index();pd.testing.assert_index_equal(a.index,b.index);np.testing.assert_allclose(a.loss,b.loss,rtol=1e-12,atol=1e-14)
    assert len(a)==972
    print('PASS CROSS972 inclusive diagonal324, only648 additional',flush=True)
    for k,method in [(5,'I'),(22,'G'),(63,'D')]:
        rows=a.xs((k,method),level=['k','method']).reset_index();v=read(OUT/'transfer.csv')
        for anchor,col in [(5,'new5'),(22,'new22')]:
            left=rows[rows.anchor.eq(anchor)].set_index(['branch','block','h']).loss.sort_index();right=v[v.k.eq(k)].set_index(['branch','block','h'])[col].sort_index();np.testing.assert_array_equal(left.to_numpy(),right.to_numpy())
    band=read(OUT/'band.csv').set_index(['cut','h','k','ticker','side']).sort_index();other=read(ROOT/'early_589/BAND.csv').set_index(['cut','h','k','ticker','side']).sort_index();pd.testing.assert_index_equal(band.index,other.index)
    for c in band:
        if c in ['n','others','other_dates','dates']:np.testing.assert_array_equal(band[c],other[c])
        else:np.testing.assert_allclose(band[c],other[c],rtol=1e-12,atol=1e-14)
    print('PASS BAND',len(band),'rows all counts/exact maturity and interval endpoints',flush=True)
    bits=read(OUT/'bits.csv').sort_values(['end','ticker']).reset_index(drop=True);reported=read(ROOT/'early_589/BITS.csv').sort_values(['end','ticker']).reset_index(drop=True)
    pd.testing.assert_frame_equal(bits,reported[bits.columns]);print('PASS BITS',len(bits),flush=True)
    val,diag,parts,transfer,support=[read(ROOT/'early_589'/(file+'.csv')) for file in ('validation','diagnostics','decomposition','transfer','support')]
    val=val.merge(read(ROOT/'early_589/unbounded.csv').rename(columns={'loss':'unbounded'}),on=KEY,validate='one_to_one')
    pd.testing.assert_frame_equal(out,criteria(val,diag,parts,transfer,support))
    print('PASS criteria',out.passed.sum(),'of',len(out),flush=True)
    coef(OUT/'coef.csv')
