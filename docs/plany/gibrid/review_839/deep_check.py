"""Independent deep839 evaluator. Historical payload gate is CLOSED by default."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from .deep_check_blocks import block_tables
from .deep_check_outer import outer_tables
from .deep_check_metadata import target_calendar,crossh_groups
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
KEYS={
 'summary':['branch','block','h'], 'direction_cost':['branch','block','h','pair'],
 'profile_days':['branch','block','h','pair','grouping','group'],
 'profile_totals':['branch','block','h','pair','grouping'],
 'name_gain':['branch','block','h','pair','ticker'],
 'component_gain':['branch','block','h','rule'],'borrowed_gain':['branch','block','h','rule','state'],
 'query_identity':['branch','block','h','date'],'delta_norms':['branch','block','h','ticker'],
 'rank_spectra':['branch','block','h','kind','index'],'source_coverage':['branch','block','h'],
 'source_state':['branch','block','h','control','vintage'],'concentration':['branch','block','h','control'],
 'daily_extremes':['branch','block','h','control','tail','rank'],
 'target_extremes':['branch','block','h','control','tail','rank','ticker']}


def authorize():
    a=json.loads((HERE/'deep_check_READ_AUTH.json').read_text())
    assert a.get('scope')=='DEV2016_2018_FIXED839_DEEP_ONLY' and a.get('read_allowed') is True,'STOP before quality/payload: root deep authorization absent'
    q=json.loads((HERE/'quality_validation.json').read_text())
    assert q.get('passed') is True,'independent quality required'
    fit=json.loads((HERE/'fit_validation.json').read_text());assert fit['passed'] and len(fit['artifacts'])==54
    return fit


def compare(name,expected):
    actual=pd.read_csv(BASE/'deep_839'/f'{name}.csv',dtype={'block':str,'vintage':str},keep_default_na=False)
    own=pd.DataFrame(expected)
    assert set(actual)==set(own),(name,'schema',set(actual)^set(own))
    key=KEYS[name];actual=actual.sort_values(key).reset_index(drop=True);own=own.sort_values(key).reset_index(drop=True)
    assert len(own)==len(actual),(name,len(own),len(actual))
    for col in actual:
        if pd.api.types.is_numeric_dtype(own[col]):
            np.testing.assert_allclose(pd.to_numeric(actual[col]),own[col],atol=2.e-11,rtol=2.e-12,equal_nan=True,err_msg=name+':'+col)
        else:assert actual[col].astype(str).equals(own[col].astype(str)),(name,col)
    return len(actual)


def historical():
    fit=authorize()  # BEFORE any source, currentY, forecast payload or quality table reader.
    from models_v2.gl3v.gibrid.screen591 import source
    # This reader is dev-only; target dates are independently obtained from private calendars.
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    tables={};artifacts=[]
    for item in fit['artifacts']:
        name=item['file'];tag,block,htext=name[:-4].split('_');h=int(htext)
        assert tag in frames and h in (1,5,22)
        path=BASE/'early_839'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        with np.load(path,allow_pickle=False) as archive,np.load(BASE/'early_828'/('evaluate_'+name),allow_pickle=False) as old:
            a={k:archive[k] for k in archive.files};y=old['y'];assert int(a['h'])==h
            np.testing.assert_array_equal(a['query_s'],old['s']);np.testing.assert_array_equal(a['query_LJ'],old['L_J'])
            refs={r:old[r] for r in ('XP','T0','C_J','L_J','D','R')}
        refs.update(zip(('C','I','S','K'),a['forecasts']))
        for folder,selection in [('early_835',[('F835',1)]),('early_837',[('V837',2)]),('early_838',[('N838',0),('A838',1),('K838',3)])]:
            with np.load(BASE/folder/name,allow_pickle=False) as old:refs.update({r:old['forecasts'][j] for r,j in selection})
        key=dict(branch=tag,block=block,h=h);ok,w=block_tables(a,y,refs,key,tables)
        if 'Q' not in block:
            targets=np.full(y.shape,np.datetime64('NaT'),dtype='datetime64[D]')
            for i,ticker in enumerate(a['names']):
                d=frames[tag].loc[frames[tag].ticker==ticker,'date'].to_numpy(dtype='datetime64[D]')
                targets[:,i]=target_calendar(np.sort(d),a['query_s'],h)
            outer_tables(a,y,refs,targets,ok,w,key,tables)
        artifacts.append(dict(file=name,sha256=item['sha256']))
    counts={name:compare(name,rows) for name,rows in tables.items()}
    events=[dict(branch=r['branch'],ticker=r['ticker'],h=r['h'],origin=r['origin'],target=r['target']) for r in tables['target_extremes'] if r['target_known']]
    cross=crossh_groups(events)
    result=dict(passed=True,tables=counts,artifacts=artifacts,new_forecasts=False,fit=False,
        independent_literal_profile_scale=True,exact_crossh_target_groups=len(cross),
        source_model_admission=False,predictor_admission=False,
        table_sha256={name:hashlib.sha256((BASE/'deep_839'/f'{name}.csv').read_bytes()).hexdigest() for name in counts})
    target=HERE/'deep_check_validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent fixed839 deep tables; no new forecasts or fit')


if __name__=='__main__':
    if '--historical' in sys.argv:historical()
    else:
        from .deep_check_synthetic import run
        run();print('PASS: synthetic only; historical gate remains separate')
