"""Cross-check frozen metadata, chronology and the six ledger contrasts."""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from synthetic import guard,HERE
from selector import ACTIONS,NAMES,B,I,CONTRAST
KEY=["branch","block","h"]

def read(file):
    return pd.read_csv(file,float_precision='round_trip',keep_default_na=False,na_values=[''])

def exact_repeat(df):
    view=df[df.block.isin([f"2015Q{n}" for n in range(1,5)])].drop(columns="branch")
    assert len(view)>0 and view.duplicated(keep=False).all()

def checks(folder):
    guard()
    a=read(folder/'codes.csv')
    b=read(folder/'forecasts.csv')
    p=read(folder/'params.csv')
    for table in (a,b,p):exact_repeat(table)
    print("2015 prefix recurrence PASS")
    assert len(a)==18*17 and all(len(g)==17 for _,g in a.groupby(KEY))
    assert np.array_equal(a['C'].to_numpy(),np.where(a.odd==a.even,a.A,a.U))
    assert a.loc[a.odd==a.even].odd.eq(a.loc[a.odd==a.even].A).all()
    assert a.q_count.ge(2).all()
    codes=a.set_index(KEY+['ticker'])
    q=p.pivot(index=KEY+['ticker','quarter'],columns="j",values=["U","K"])
    pool=q.xs('all',level='quarter').sort_index()
    t=codes.sort_index()
    for name in ['U','I','A','odd','even']+B+I:
        f=pool.U*0 if name.startswith('I') else pool.U
        if name!='U':
            src=q.xs(name if name in ['odd','even'] else 'all',level='quarter').K.sort_index()
            if name in B+I:
                src=src.copy()
                src.iloc[:]=np.roll(src.to_numpy().reshape(-1,17,3),-int(name[1:]),axis=1).reshape(-1,3)
            f=f+src
        expected=f.idxmin(axis=1)
        assert not ((expected!=t[name])&(np.abs(f.min(axis=1)-f.to_numpy()[np.arange(len(t)),t[name].map({5:0,22:1,63:2})])>1e-14)).any()
    print('codes, donor permutations and ties PASS',len(a),len(b),len(p))
    lab=read(folder/'labels.csv')
    de=read(folder/'dates.csv')
    stat=read(folder/'checks.csv')
    tab=read(folder/'ledger.csv')
    for df in (lab,de,stat,tab):exact_repeat(df)
    assert len(tab)==1068 and tab.attempts.sum()==702 and not tab.duplicated(KEY+['rule','kind','ticker']).any()
    assert len(lab)==len(b) and set(lab.status)<=set(['ok','zero','outside','unavailable'])
    for k,g in tab[tab.kind!='name'].groupby(KEY):
        g=g.set_index('rule')
        assert len(g)==48
        c=g.loc[CONTRAST]
        assert np.allclose(g.dropna(subset=['within']).eval('m17-day-within'),0,rtol=0,atol=1e-12)
        for tag in CONTRAST:
            left,right=tag.split('/')
            assert abs(c.at[tag,'m17']-(g.at[right,'m17']-g.at[left,'m17']))<1e-12
        alpha=codes.loc[k].alpha.iloc[0]
        assert abs(c.at['C/R','m17']-alpha*c.at['C/A','m17']-(1-alpha)*c.at['C/U','m17'])<1e-12
        assert abs(c.at['A/U','K']-c.at['A/U','J']-c.at['A/U','K_minus_J'])<1e-12
    names=tab[tab.kind=='name'].groupby(KEY+['rule']).m17.sum()
    contrast=tab[tab.kind=='contrast'].set_index(KEY+['rule']).m17
    np.testing.assert_allclose(names,contrast.reindex(names.index),rtol=0,atol=1e-12)
    dates=de.groupby(KEY+['rule']).gain.sum()
    np.testing.assert_allclose(dates,contrast.reindex(dates.index),rtol=0,atol=1e-12)
    passes=stat.groupby(['branch','hyp','external']).passed.sum().unstack()
    print(passes)
    print("ledger PASS",len(tab),len(lab),len(de))
if __name__=="__main__":checks(HERE/sys.argv[1])
