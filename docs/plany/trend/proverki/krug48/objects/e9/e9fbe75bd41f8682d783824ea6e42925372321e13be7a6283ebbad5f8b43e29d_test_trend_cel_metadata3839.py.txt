"""Frozen historical opening caps; metadata only, no historical return reads."""
import importlib.util
import os
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'trend'))
import cel_vorota as V39
import cel_doc38 as DOC38
import cel_doc39 as DOC39

OLD={2:0,3:2,4:4,5:7,6:10,7:13,8:17,9:24,10:29,11:47,12:54,13:61,
     14:66,15:74,16:80,17:82,18:86,19:92,20:96,21:96,22:96,23:99,
     24:102,25:107,26:111,27:114,28:114,29:116,30:116,31:119,
     32:120,33:120,34:120,35:120,36:120,37:120}


def stage38():
    # Canonical tests always use the installed shared module unless the runner opts in.
    configured=os.environ.get('TREND_STAGED38_VOROTA')
    if configured is None:return V39
    p=Path(configured)
    assert p.is_file(),configured
    spec=importlib.util.spec_from_file_location('metadata_only_staged38',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def metadata(n):
    return [dict(s3=f'S3_metadata_{i}',s4=f'S4_metadata_{i}') for i in range(1,n+1)]


def test_frozen_caps_are_121_with_unchanged_older_history_not_dynamic_tail(monkeypatch):
    with monkeypatch.context() as m:
        m.delenv('TREND_STAGED38_VOROTA',raising=False)
        assert stage38() is V39
    for module,rounds in [(stage38(),(38,)),(V39,(38,39))]:
        assert {k:v for k,v in module.OPENED_BEFORE.items() if k<=37}==OLD
        for k in rounds:
            assert type(module.OPENED_BEFORE[k]) is int and module.OPENED_BEFORE[k]==121
            monkeypatch.setattr(module,'read_rows',lambda path:metadata(137))
            expected=[(r['s3'],r['s4']) for r in metadata(121)]
            assert module.opened_pairs(k)==expected
            monkeypatch.setattr(module,'read_rows',lambda path:metadata(200))
            assert module.opened_pairs(k)==expected  # future append does not move baseline.
            assert len(module.opened_pairs(k))!=123  # two nonstandard views are not openings.


def test_default_build38_reads_real_metadata_cap_without_opened_override(tmp_path,monkeypatch):
    module=stage38();seen=[]
    monkeypatch.setattr(module,'read_rows',lambda path:metadata(137))
    monkeypatch.setattr(DOC38,'V',module)
    def render(df,text,root,opened):
        seen.append(opened);return 'metadata stub rendered'
    monkeypatch.setattr(DOC38,'render',render)
    assert DOC38.build(pd.DataFrame(),root=tmp_path)=='metadata stub rendered'
    assert seen==[[(r['s3'],r['s4']) for r in metadata(121)]]


def test_actual_public39_metadata_then_real_renderer_api_without_invented_override(monkeypatch):
    monkeypatch.setattr(V39,'read_rows',lambda path:metadata(150))
    pairs=V39.opened_pairs(39)
    assert pairs==[(r['s3'],r['s4']) for r in metadata(121)]
    # DOC39 currently has no opened parameter or automatic history lookup.
    # Exercise its unchanged public API through the existing synthetic renderer fixture.
    from test_trend_cel39 import test_renderer_long_names_tables60_and_never_uses_active_only_victory
    test_renderer_long_names_tables60_and_never_uses_active_only_victory(monkeypatch)
