"""Independent bounded source-quality audit; no predictive metrics or new forecasts."""
from pathlib import Path
import importlib.util
import hashlib
import io
import numpy as np
import pandas as pd
D=Path(__file__).parent
s=importlib.util.spec_from_file_location('checked66',D/'krugi66_71.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=D.parents[3];DATA=ROOT/'data/regen/gl3v_gibrid'
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}
CAP=pd.Timestamp('2026-02-03')


def checks(p,rv=None):
    values=p[['rv','jump']].to_numpy()
    return dict(n=len(p),missing=int(p[['rv','jump']].isna().any(axis=1).sum()),
       rv_diff=0 if rv is None else int((~np.isclose(p.rv.to_numpy(),np.asarray(rv),rtol=1e-12,atol=1e-14)).sum()),
       negative=int(p.jump.lt(0).sum()),above=int(p.jump.gt(p.rv).sum()),
       nonfinite=int((~np.isfinite(values)).any(axis=1).sum()))


def source(end):
    end=pd.Timestamp(end);assert end<=CAP
    p=pd.read_parquet(a.prev.PRICE,columns=['ticker','date','rv','jump'],filters=[('date','<=',end)])
    assert p.date.le(end).all() and p.ticker.nunique()==17
    assert not p.duplicated(['ticker','date']).any()
    return p


def audit():
    rows=[]
    for period,end in ENDS.items():
        for h in (1,5,22):
            forecast=pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet',columns=['ticker','tp','rv'])
            assert forecast.tp.notna().all() and forecast.tp.le(CAP).all()
            for cut,limit in [('forecast',pd.Timestamp(end)),('target',forecast.tp.max())]:
                raw=source(limit).rename(columns={'date':'tp','rv':'source_rv'})
                p=forecast.merge(raw,on=['ticker','tp'],how='left',validate='one_to_one').rename(columns={'rv':'target_rv','source_rv':'rv'})
                rows.append(dict(period=period,h=h,cut=cut,**checks(p,p.target_rv)))
                if cut=='target':assert all(rows[-1][k]==0 for k in ('missing','rv_diff','negative','above','nonfinite'))
    for end in ('2016-12-31','2018-12-31'):
        raw=source(end);rows.append(dict(period=end,h=0,cut='history',**checks(raw)))
        assert all(rows[-1][k]==0 for k in ('missing','rv_diff','negative','above','nonfinite'))
    table=pd.DataFrame(rows)
    expected=pd.read_csv(io.StringIO((ROOT/'docs/plany/gibrid/JUMP_INPUT_315.txt').read_text()),sep=r'\s+',dtype={'period':str})
    pd.testing.assert_frame_equal(table.drop(columns='nonfinite'),expected,check_exact=True)
    assert table.loc[table.cut.eq('forecast'),'nonfinite'].equals(table.loc[table.cut.eq('forecast'),'missing'])
    print(table.to_string(index=False))
    print('PASS exact 20 published rows, including missing counts at original ENDS')
    print('PASS target cut bounded by each exact forecast max(tp), all <=2026-02-03; no target rows removed')
    print('PASS history2014–2016/2014–2018 finite and 0<=jump<=rv')
    print('SOURCE',a.prev.PRICE)
    print('REPORT_SHA256',hashlib.sha256((ROOT/'docs/plany/gibrid/JUMP_INPUT_315.txt').read_bytes()).hexdigest())


if __name__=='__main__':audit()
