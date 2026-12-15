"""Independent DM and 3x3 Holm for strict-branch benchmark tables."""
from pathlib import Path
import importlib.util
import math
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('a36',Path(__file__).with_name('krug36.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
UP=Path('/Users/nilysenok/Developer')
spec588=importlib.util.spec_from_file_location('independent_compact588_bench',Path(__file__).with_name('compact588.py'))
compact588=importlib.util.module_from_spec(spec588);spec588.loader.exec_module(compact588)


def forecast_panels(n,h,root):
    if n>=588:
        for key in ('P22','P5','P63'):
            path=compact588.DATA/f'krug_{n}'/f'H{n}_{key}_full_h{h}.parquet'
            name=f'H{n}_{key}'
            columns=['ticker','date','tp','rv',name]
            yield path,compact588.read_registered(path,columns=columns),name
    else:
        paths=sorted(root.glob(f'H{n}*_full_h{h}.parquet'))
        for path in paths:
            p=pd.read_parquet(path);name=next(c for c in p if c.startswith(f'H{n}'))
            yield path,p,name


def loss_pvalue(g,name,h):
    ratio=g.rv/g[name];delta=g.base_loss-(ratio-1-np.log(ratio))
    d=(delta/(17*g.groupby('ticker').ticker.transform('size'))).groupby(g.date).sum().to_numpy()
    count=len(d);lag=max(h-1,int(4*(count/100)**(2/9)));c=d-d.mean()
    variance=np.dot(c,c)
    variance+=sum(2*(1-k/(lag+1))*np.dot(c[k:],c[:-k]) for k in range(1,lag+1))
    return math.erfc(abs(d.sum()/math.sqrt(variance))/math.sqrt(2))


def audit(n):
    root=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    table=pd.read_csv(Path('docs/plany/gibrid')/f'krug_{n}'/'DM_BENCHMARKS.csv')
    computed=[]
    for h in (1,5,22):
        for path,p,name in forecast_panels(n,h,root):
            hj=a.load('full',h)[['ticker','date','tp','rv','B']].rename(columns={'B':'base'})
            lgpath=UP/'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady'/f'LGBM_NH_full_h{h}{"k1" if h==22 else ""}.parquet'
            xgpath=UP/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x026'/f'XGB_X026_h{h}.parquet'
            for benchmark,base in [('harj',hj),('lgbm',pd.read_parquet(lgpath).rename(columns={'f':'base'})),('xgb',pd.read_parquet(xgpath).rename(columns={'f':'base'}))]:
                base=base.loc[base.rv.gt(0),['ticker','date','tp','rv','base']].copy()
                if benchmark=='lgbm' and h==5:
                    losses=pd.read_parquet(lgpath.with_name('LGBM_NH_POTERI_full_h5.parquet'))
                    base=base.merge(losses[['ticker','date','loss']],on=['ticker','date'],validate='one_to_one').rename(columns={'loss':'base_loss'})
                else:
                    v=base.rv/base.base;base['base_loss']=v-1-np.log(v)
                m=p.merge(base,on=['ticker','date'],suffixes=('','_ref'),how='outer',validate='one_to_one')
                assert m[name].notna().all() and m.base.notna().all()
                np.testing.assert_array_equal(m.tp,m.tp_ref);np.testing.assert_array_equal(m.rv,m.rv_ref)
                for period in ('full','full_bez2022'):
                    g=m if period=='full' else m.loc[m.date.dt.year.ne(2022)]
                    value=loss_pvalue(g,name,h)
                    computed.append(dict(pravilo=name,h=h,period=period,benchmark=benchmark,p2=value))
    p=pd.DataFrame(computed)
    for _,g in p.groupby(['pravilo','period']):
        assert len(g)==9
        p.loc[g.index,'p2_holm9']=a.old.holm(g.p2.to_numpy())
        harj=g.loc[g.benchmark.eq('harj')]
        p.loc[harj.index,'p2_holm3_harj']=a.old.holm(harj.p2.to_numpy())
    keys=['pravilo','h','period','benchmark'];cols=['p2','p2_holm9','p2_holm3_harj']
    np.testing.assert_allclose(p.set_index(keys).sort_index()[cols],table.set_index(keys).sort_index()[cols],rtol=1e-10,atol=1e-13)
    print(n,len(table),'pairwise DM and independent 3x3 Holm: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [36,37,38]:audit(n)
