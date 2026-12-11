"""Both completed C109 saved roles, exact science/arrays/IDs and full monetary metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import c104_artifacts as artifacts
from c109_independent_stage import verify,payloads,NAMES
from c109_independent_saved_money import close,compare_frame


def _tables(root,view):
    return {key:artifacts.verify_table(root,record) for key,record in view['artifacts'].items()}


def _candidate(a,b):
    keys=['fit_cutoff','group']
    x=a['model_fits'].sort_values(keys,na_position='first').reset_index(drop=True)
    y=b['model_fits'].sort_values(keys,na_position='first').reset_index(drop=True)
    if not np.array_equal(x[['model_id','valid','reason','n']].to_numpy(),y[['model_id','valid','reason','n']].to_numpy()):
        raise ValueError('independent scientific fit/no-fit/cold/group identities differ')
    keys=['model_id','head','selected_order'];x=a['model_selected'].sort_values(keys);y=b['model_selected'].sort_values(keys)
    fields=['sample_id','target_ticks','weight']+['b'+str(i) for i in range(8)]
    try:
        pd.testing.assert_frame_equal(x[fields].reset_index(drop=True),y[fields].reset_index(drop=True),check_dtype=False,check_exact=True)
    except AssertionError as error:
        raise ValueError('independent selected IDs/targets/weights/bins differ')
    compare_frame(a['model_predictions'],b['model_predictions'],['clock','ticker','model_id','head'],
                  ['score_ticks','fit_cutoff','role'],exact=True)


def compare(independent_out,author_out=None):
    own=verify(independent_out)
    if own['role']!='independent':
        raise ValueError('independent output must finish first')
    if author_out is None or not Path(author_out).exists():
        return dict(status='DEFERRED',reason='author unavailable; independent output preserved',historical_reruns=0)
    try:
        author=verify(author_out)
    except FileNotFoundError:
        return dict(status='DEFERRED',reason='author not complete; no repeat requested',historical_reruns=0)
    if author['role']!='author':
        raise ValueError('author output role required')
    ar,aa=payloads(independent_out);br,bb=payloads(author_out)
    if list(aa)!=list(bb):
        raise ValueError('both-role callback inventory differs')
    arrays=views=0;maximum=0.
    for name in aa:
        for key,av in aa[name]['views'].items():
            bv=bb[name]['views'][key];a,b=_tables(ar,av),_tables(br,bv)
            compare_frame(a['positions'],b['positions'],['ticker','bar'],['vremya','position'],exact=True)
            compare_frame(a['dni'],b['dni'],['ticker','den'],['net','eksp','vhody','oborot','komissiya'])
            difference=abs(a['dni'].sort_values(['ticker','den']).net.to_numpy(float)-b['dni'].sort_values(['ticker','den']).net.to_numpy(float))
            maximum=max(maximum,float(difference.max()) if len(difference) else 0.)
            for table in ('best5_ranking','best5_selected'):
                compare_frame(a[table],b[table],['rank'],['trade_id','ticker','vhod','removed'],exact=True)
            if not close(av['metrics'],bv['metrics']):
                raise ValueError('independent full6+9/year/AUX metric schema/values differ')
            if name in NAMES:
                _candidate(a,b)
            arrays+=int(a['positions'].ticker.nunique());views+=1
    return dict(status='PASS',arrays=arrays,views=views,exact_models_actions=True,
                max_abs_money_error=maximum,historical_reruns=0,external_market_calls=0,fit_calls=0)
