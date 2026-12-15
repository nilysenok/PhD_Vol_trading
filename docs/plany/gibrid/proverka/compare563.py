"""K566. Independent gate and numeric output verification."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_563'
KEY=['branch','block','h','k']
COEFF=['cut','h','ticker','model']

def read(file):
    return pd.read_csv(file,float_precision='round_trip')

def criteria(loc):
    table,diag,parts,extra,unbounded=[read(loc/(x+'.csv')) for x in ('validation','diagnostics','decomposition','extra','unbounded')]
    ref=read(ROOT/'proverka/early_562/validation.csv').set_index(KEY).sort_index()
    v=table.set_index(KEY).sort_index();pd.testing.assert_index_equal(v.index,ref.index)
    edge=unbounded.set_index(KEY).sort_index().loss
    v['U']=v.reset_index().merge(extra[extra.k.eq(5)].drop(columns='k'),on=KEY[:-1],validate='many_to_one').set_index(KEY).loss
    v['K']=extra[extra.k.eq(63)].set_index(KEY).loss
    assert v.U.notna().all() and v.K.notna().sum()==54
    winners=(v.model<v.control)&(v.model<v.v0)&(v.model<v.diagonal)&(v.model<edge)&(v.model<ref.model)&(v.model<v.U)&(v.K.isna()|(v.model<v.K))
    parts=parts.set_index(['branch','h','rule'])
    rows=[]
    for h in (1,5,22):
        for k in (5,22,63):
            rec=dict(h=h,k=k,passed=True)
            for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
                w=winners.xs((branch,h,k),level=['branch','h','k'])
                d=diag[(diag.branch==branch)&(diag.h==h)]
                assert d.ticker.nunique()==len(d)==17
                q=int(w.loc[w.index.str.contains('Q')].sum())
                pers=parts.loc[(branch,h,f'P{k}'),'personal']<parts.loc[(branch,h,'I'),'personal']
                changed=int((d[f'changed{k}']>0).sum())
                score=bool(d.score_p.sum()<d.score_v.sum()) if k==22 else True
                rec.update({branch+'_'+name:val for name,val in dict(annual=w.loc[year],quarters=q,personal=pers,changed=changed,weighted_ok=score).items()})
                rec['passed']&=bool(w.loc[year] and q>=needed and pers and changed>=9 and score)
            rows.append(rec)
    return pd.DataFrame(rows)

def own():
    output=criteria(OUT)
    print(output.to_string(index=False),flush=True)
    file=ROOT/'proverka/ADMISSION_563.csv'
    if file.exists():pd.testing.assert_frame_equal(output,read(file))
    else:output.to_csv(file,index=False)
    return output

def compare(name,cols):
    a=read(OUT/f'{name}.csv').set_index(cols).sort_index()
    b=read(ROOT/f'early_563/{name}.csv').set_index(cols).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    assert not set(b)-set(a),set(b)-set(a)
    err=0
    for c in b:
        x=a[c].to_numpy();y=b[c].to_numpy()
        if pd.api.types.is_integer_dtype(y):np.testing.assert_array_equal(x,y,err_msg=c)
        else:
            np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-14,err_msg=c)
            err=max(err,float(np.nanmax(abs(x-y))))
    print('PASS',name,len(b),err,flush=True)

def coef(file):
    a=read(file)
    if file.parent!=OUT:a=pd.concat([a,read(OUT/"coef.csv")],ignore_index=True)
    b=read(ROOT/('early_563' if file.parent==OUT else 'deep_563')/'COEF.csv').set_index(COEFF).sort_index()
    assert b.index.is_unique and b.index.get_level_values('cut').nunique()==(13 if file.parent==OUT else 45)
    cols=['c','d','b']+[f'b{j}' for j in range(12)]
    assert not a.drop_duplicates(COEFF+cols).duplicated(COEFF).any()
    a=a.drop_duplicates(COEFF).set_index(COEFF).sort_index()
    assert not (b.loc[~b.active].n.ge(22)&b.loc[~b.active].c.gt(0)).any()
    b=b.loc[b.active];pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a.n,b.n)
    largest=0.;fail=[]
    for c in cols:
        x,y=a[c].to_numpy(),b[c].to_numpy()
        np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
        for i in np.flatnonzero(abs(x-y)>1e-14+1e-12*abs(y)):
            fail.append(dict(zip(COEFF,a.index[i]),column=c,own=x[i],reported=y[i],delta=abs(x[i]-y[i]),limit=1e-14+1e-12*abs(y[i])))
        if np.isfinite(x).any():largest=max(largest,np.nanmax(abs(x-y)))
    print('COEF',len(a),b.index.get_level_values('cut').nunique(),'max component',largest,'strict exceedances',len(fail),'own max residual',a.residual.max(),flush=True)
    if fail:
        pd.DataFrame(fail).to_csv(file.parent/'COEF_EXCEED_563.csv',index=False,mode='x')
        raise AssertionError('component tolerance')

if __name__=='__main__':
    out=own()
    for name in ['validation','unbounded','extra']:compare(name,KEY)
    compare('decomposition',['branch','h','rule'])
    compare('diagnostics',['branch','h','ticker'])
    pd.testing.assert_frame_equal(out,criteria(ROOT/'early_563'))
    print('PASS criteria',out.passed.sum(),'of',len(out),flush=True)
    coef(OUT/'coef.csv')
