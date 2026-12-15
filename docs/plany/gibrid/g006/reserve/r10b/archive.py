"""One pre-registered R10B diagnostic, outside the forecast engine."""
from pathlib import Path
import subprocess
import sys
import hashlib
import csv
import numpy as np
import pandas as pd
from signal_close import classify

HERE = Path(__file__).resolve().parent
RES = HERE.parent
DOC = RES.parents[1]
ROOT = DOC.parents[2]
CARD = RES/'R10B.md'
OUT = HERE/'out'
XGB = ROOT.parent/'PhD_Vol_trading_gl3v_xgb'
BARS = XGB/'moex_discovery/data/dataset_final/01_stocks/candles_10m'
RV = XGB/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
KEY = ['ticker','date','tp','rv']
START = pd.Timestamp('2014-01-01')
STOP = pd.Timestamp('2020-01-01')


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def sha(a):
    return hashlib.sha256(a).hexdigest()


def digest(frame):
    return sha(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes())


def check():
    if not __debug__ or ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('workspace')
    if OUT.exists() or sys.argv[1:]!=['--diagnostic-r10b']:
        raise ValueError('single diagnostic only')
    for f in [CARD,*HERE.glob('*.py'),RES/'r9/out/matrix.csv',DOC/'deep_530/sources.csv']:
        assert git('show','HEAD:'+str(f.relative_to(ROOT)))==f.read_bytes()
    for f in [RES/'inventory.csv',RES/'r1/roster.csv']:
        assert git('show','c6b68beac:'+str(f.relative_to(ROOT)))==f.read_bytes()
    return subprocess.check_output([sys.executable,'-B','-W','error','-m','pytest','-q',
        '-p','no:cacheprovider','test_intervals.py','test_signal_close.py','test_aggregation.py'],cwd=HERE)


def load_panel():
    inv = pd.read_csv(RES/'inventory.csv')
    roster = pd.read_csv(RES/'r1/roster.csv')
    cols = ['n','pravilo','family']
    pd.testing.assert_frame_equal(inv[cols],roster[cols],check_exact=True)
    assert len(inv)==1053 and inv.pravilo.is_unique and inv.ensemble.eq('closed').all()
    f = np.empty((4284,1053),dtype='<f8')
    base = None
    with (OUT/'inputs.csv').open('x') as out:
        reg = csv.writer(out,lineterminator='\n')
        reg.writerow(['j','rule','date_max','n','sha'])
        for j,r in inv.iterrows():
            rule = r.pravilo
            path = ROOT/'data/regen/gl3v_gibrid'/f'krug_{r.n}/{rule}_T2019_h22.parquet'
            p = pd.read_parquet(path,columns=KEY+[rule]).sort_values(KEY[:3]).reset_index(drop=True)
            if base is None:
                base = p[KEY].copy()
                assert len(base)==4284 and base.ticker.nunique()==17 and base.groupby('ticker').size().eq(252).all()
                assert not base.duplicated(KEY[:2]).any() and not base.duplicated(['ticker','tp']).any()
                assert base.notna().all(axis=None) and base.date.dt.year.eq(2019).all() and base.tp.gt(base.date).all()
                assert np.isfinite(base.rv).all() and base.rv.gt(0.).all()
            pd.testing.assert_frame_equal(base,p[KEY],check_exact=True)
            f[:,j] = p[rule].to_numpy(dtype=float)
            value = sha(f[:,j].tobytes())
            assert value==roster.digest.iloc[j] and (f[:,j]>0).all() and np.isfinite(f[:,j]).all()
            reg.writerow([j,rule,str(base.date.max().date()),len(p),value])
    expected = pd.read_csv(RES/'r9/out/matrix.csv').set_index('decoder').loc['index','forecast_sha']
    assert sha(f.tobytes())==expected
    return base,f


def states(keys):
    axis = pd.read_parquet(RV,columns=['ticker','date','rv'],filters=[
        ('date','>=',START),('date','<',STOP)])
    axis = axis[axis.ticker.isin(keys.ticker.unique())].sort_values(['ticker','date']).reset_index(drop=True)
    prefix = axis[axis.date.dt.year<2019].reset_index(drop=True)
    assert digest(prefix)=='71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc'
    pd.testing.assert_frame_equal(axis.loc[axis.date.dt.year==2019,['ticker','date']].reset_index(drop=True),
                                  keys.reset_index(drop=True),check_exact=True)
    refs = pd.read_csv(DOC/'deep_530/sources.csv').set_index(['end','ticker'])
    inputs, rows = [],[]
    for name,q in keys.groupby('ticker',sort=True):
        t = axis.date[axis.ticker==name]
        cols = ['timestamp','open','high','low','close','volume']
        candles = pd.read_parquet(BARS/f'{name}.parquet',columns=cols,filters=[
            ('timestamp','>=',START),('timestamp','<',STOP)])
        assert candles.timestamp.ge(START).all() and candles.timestamp.lt(STOP).all()
        norm = candles.astype({c:'float64' for c in cols[1:]})
        norm.timestamp = norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name)
        norm = norm.sort_values('timestamp').reset_index(drop=True)
        spec = refs.loc[('2019-12-31',name)]
        assert len(norm)==spec.rows and digest(norm)==spec.sha256
        inputs.append(dict(ticker=name,n=len(norm),sha=spec.sha256))
        observed = classify(t,candles,q.date)
        for _,group in q.groupby(q.date.dt.quarter):
            cut = group.date.iloc[-1]
            clip = classify(t[t<cut],candles[candles.timestamp<cut],q.date[q.date<=cut])
            pd.testing.assert_frame_equal(clip,observed.iloc[:len(clip)],check_exact=True)
        rows.append(observed.assign(ticker=name))
    pd.DataFrame(inputs).to_csv(OUT/'bars.csv',index=False)
    joined = pd.concat(rows,ignore_index=True)
    pd.testing.assert_frame_equal(joined[['ticker','date']],keys,check_exact=True)
    return joined.assign(quarter=joined.date.dt.quarter)


def run():
    from fractions import Fraction
    import json
    from aggregation import evaluate, serialize
    tests = check()
    OUT.mkdir(exist_ok=False)
    (OUT/'tests.txt').write_bytes(tests)
    base,f = load_panel()
    keys = base[['ticker','date']]
    labels = states(keys)
    labels.to_csv(OUT/'labels.csv',index=False)
    with (OUT/'register.csv').open('x') as out:
        print('id,period,h,attempts,pairs,numbers,kind',file=out)
        print('R10B,T2019,22,1,1,12,diagnostic',file=out)
    bounds,w = evaluate(base.rv.to_numpy(), f, labels.ticker.to_numpy(), labels.quarter.to_numpy(),
                        labels.M.to_numpy(), labels.Z.to_numpy())
    with (OUT/'certificate.json').open('x') as out:
        json.dump(serialize(bounds,w),out,separators=(',',':'),allow_nan=False)
        out.write('\n')
    with (OUT/'bounds.csv').open('x') as out:
        print('measure,lower,upper,status',file=out)
        for k,(lo,hi) in bounds.items():
            a = (lo*10**12).__floor__()
            b = (hi*10**12).__ceil__()
            def fixed(v):
                return f'{v//10**12}.{v%10**12:012d}'
            assert 0<=lo<=hi
            flag = ''
            if k.startswith('C_'):
                flag = 'excluded' if lo>Fraction(31,100) else 'witness' if hi<=Fraction(31,100) else 'open'
            print(k,fixed(a),fixed(b),flag,sep=',',file=out)
    with (OUT/'manifest.csv').open('x') as out:
        print('path,sha256',file=out)
        for p in [CARD,*sorted(HERE.glob('*.py')),*sorted(OUT.glob('*'))]:
            if p.name!='manifest.csv':
                print(p.relative_to(ROOT),sha(p.read_bytes()),sep=',',file=out)


if __name__=='__main__':
    run()
