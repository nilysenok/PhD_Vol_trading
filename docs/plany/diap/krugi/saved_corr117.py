"""Only R archives. No strategy invocation or V rows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c104_saved_money import helpers, WINDOW
from c107_independent_metrics import portfolio
from c104_artifacts import file_sha
from c110_stage import control_descriptors

ROOT = Path(__file__).resolve().parents[4]
OPEN = ROOT/'docs/plany/diap/cel/vorota'
RUN = ROOT/'data/run'


def inputs(role):
    root = RUN/f'diap_c117_{role}_01/selected'
    centre = next(root.glob('id_433131373a53352d33_*/primary'))
    legacy = next(root.glob('id_433131373a4354524c2d5336_*/original_unmasked_standard'))
    base = RUN/f'diap_s5_1734_R_{role}_01/base'
    meta = json.loads((base/'payload.json').read_text())
    assert meta.get('hash')=='d25323b9e92b479c' or meta['descriptor']['hash']=='d25323b9e92b479c'
    assert json.loads((OPEN/'13/opisanie.json').read_text())==dict(control_descriptors()['S6'],razmer=.92)
    paths = [centre/'dni.parquet',base/meta['dni']['artifact'],legacy/'dni.parquet',
             centre/'rate.parquet',legacy/'rate.parquet']
    rates = [pd.read_parquet(p).set_index('date').rate for p in paths[3:]]
    frames = [pd.read_parquet(p) for p in paths[:3]]
    # Diagnostic only. Control has unit size and linear positions, opening 13 has size .92.
    frames[-1][['net','eksp']] *= .92
    assert all(f.den.max()<=WINDOW[1] and f.ticker.nunique()==17 for f in frames)
    return list(zip(frames,[rates[0],rates[1],rates[1]])),{str(p.relative_to(ROOT)):file_sha(p) for p in paths}


def compare(role):
    books,sha = inputs(role)
    frames = []
    for days,rate in books:
        names = sorted(days.ticker.unique())
        if role=='author':
            frame = helpers()[0].ryad_portfelya(days,rate,WINDOW,names)
        else:
            frame = portfolio(days,rate,names,WINDOW)[0]
        frames.append(frame)
    values = {}
    for key,ref in zip(['1734','355_scaled_diagnostic'],frames[1:]):
        a,b = frames[0].align(ref,join='inner')
        assert len(a)==len(ref)==1760 and len(frames[0])==1765
        if role=='author':
            weekly = lambda s:s.groupby(s.index.to_period('W-FRI')).sum()
            corr = lambda x,y:float(x.corr(y))
        else:
            weekly = lambda s:s.resample('W-FRI').sum(min_count=1).dropna()
            corr = lambda x,y:float(np.corrcoef(x,y)[0,1])
        values[key]=[corr(a.r,b.r),corr(weekly(a.r),weekly(b.r)),corr(a.total,b.total)]
    return dict(values=values,days=len(a),sha=sha)


if __name__=='__main__':
    a,b = map(compare,['author','independent'])
    for k in a['values']:
        np.testing.assert_allclose(a['values'][k],b['values'][k],atol=2e-12,rtol=0)
    print(json.dumps(dict(author=a,independent=b),indent=2))
