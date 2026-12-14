import importlib.util
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit72',Path('docs/plany/gibrid/proverka/krugi72_74.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_archived_initial53_not_current_membership():
    root=a.ROOT/'calendar_g005';data=(root/'initial53_20250228.xlsx').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='1fdcdfc793f0fec2e1e2d461a1b0360500fa7cd67946a76c9eaf99483385d9e5'
    x=pd.read_excel(root/'initial53_20250228.xlsx');csv=pd.read_csv(root/'INITIAL53_ARCHIVE.csv')
    assert len(x)==53 and len(csv)==53
    tickers=set(x.astype(str).to_numpy().flatten())
    assert set(csv.ticker)<=tickers
    owners=pd.read_csv(root/'TICKER_STARTS.csv')
    initial=owners.loc[owners.source_id.eq('archive_initial53')]
    assert len(initial)==15 and set(initial.ticker)<=set(csv.ticker)
    assert not {'LSRG','OGKB'}&set(initial.ticker)


def test_same_moscow_day_publication_unavailable():
    rules,overrides,owners,volumes=a.facts()
    keys=pd.DataFrame({'ticker':['LSRG','LSRG'],'date':pd.to_datetime(['2025-04-09','2025-04-10'])})
    changed=owners.copy();changed.loc[changed.ticker.eq('LSRG'),'pub']=pd.Timestamp('2025-04-09 00:01')
    first=a.schedule(keys,3,'PUBLIC',(rules,overrides,owners,volumes))
    second=a.schedule(keys,3,'PUBLIC',(rules,overrides,changed,volumes))
    pd.testing.assert_frame_equal(first,second)
    assert not first.special.iloc[0] and first.special.iloc[1]


def test_future_announcements_and_volume_cannot_change_past():
    source=a.facts();cut=pd.Timestamp('2025-04-01')
    keys=pd.DataFrame({'ticker':['OGKB','LSRG','AFLT'],'date':pd.to_datetime(['2025-03-01','2025-03-28','2025-03-31'])})
    filtered=tuple(g.loc[(g.pub<cut) if 'pub' in g else (g.date<cut)].copy() for g in source)
    for mode in ('ALL','PUBLIC','KNOWN'):pd.testing.assert_frame_equal(a.schedule(keys,22,mode,source),a.schedule(keys,22,mode,filtered))


def test_history_tp_equal_origin_is_unavailable():
    p=pd.DataFrame({'date':pd.to_datetime(['2025-03-01','2025-03-02','2025-03-03']),'tp':pd.to_datetime(['2025-03-02','2025-03-03','2025-03-04']),'rv':[2.,4.,8.],'baseline':1.})
    sums,counts=a.ratios(p,pd.Series([0,0,0]))
    np.testing.assert_array_equal(sums,[0,0,2]);np.testing.assert_array_equal(counts,[0,0,1])


def test_prelaunch_2019_unchanged():
    keys=pd.DataFrame({'ticker':['AFLT'],'date':pd.to_datetime(['2019-01-03'])})
    result=a.schedule(keys,22,'ALL')
    assert result.Q.iloc[0]==pd.Timestamp('2019-02-04') and not result.special.iloc[0]
