"""Own saved-only C108 comparison; never invokes strategy/ETL/fit callbacks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c108_independent_saved import verify_run,close_numbers
from c108_independent_archive import iter_saved_views
from c108_independent_metrics import metrics

HEADS=dict(M1='scaled',N='nominal',D='duration',FRESH='fresh',CONT='continuation')


def author_archive(root):
    import c104_artifacts as A
    root=Path(root)
    if (root/'selected').is_dir():
        A.verify(root);root=root/'selected'
    A.verify(root);output={}
    events=[json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()]
    for event in events:
        if event['status']!='SUCCESS':
            continue
        manifest=json.loads((root/event['manifest']).read_text())
        for key,view in manifest['views'].items():
            output[(event['name'],key)]=view
    return root,output


def author_view(root,view):
    import c104_artifacts as A
    return dict(tables={k:A.verify_table(root,r) for k,r in view['artifacts'].items()},
                metrics=view['metrics'],metadata=view.get('metadata',{}))


def assert_numeric(left,right,columns,keys,tolerance=2e-12):
    left=left.sort_values(keys).reset_index(drop=True);right=right.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[keys],right[keys],check_dtype=False)
    a,b=left[columns].to_numpy(float),right[columns].to_numpy(float)
    if not np.allclose(a,b,rtol=0,atol=tolerance,equal_nan=True):
        raise ValueError('independent financial/teacher values mismatch')
    finite=np.isfinite(a)&np.isfinite(b)
    return float(np.max(abs(a[finite]-b[finite]))) if finite.any() else 0.


def candidate(own,author):
    left,right=own['tables'],author['tables']
    for table,values,keys in [('paper_campaigns',['y_exc','N','D'],['sample_id']),
        ('continuation_nodes',['y_cont'],['sample_id'])]:
        a,b=left[table],right[table]
        if table=='continuation_nodes' and a.empty and b.empty:
            continue
        if table=='paper_campaigns':
            a=a.loc[a.status=='closed'];b=b.loc[b.status=='closed']
        assert_numeric(a,b,values,keys,0.)
        pd.testing.assert_series_equal(a.set_index('sample_id').label_end.sort_index(),
            b.set_index('sample_id').label_end.sort_index(),check_names=False,check_dtype=False)
    selected=left['model_selected'];training=right['model_training']
    for _,fit in left['model_fits'].iterrows():
        head=HEADS[fit['head']];year=int(fit.year)
        other=right['model_years'].loc[(right['model_years'].year==year)&(right['model_years']['head']==head)]
        if len(other)!=1 or bool(other.iloc[0].valid)!=bool(fit.valid) or int(other.iloc[0].n)!=int(fit.n):
            raise ValueError('annual support/nofit mismatch')
        if not fit.valid:
            continue
        a=selected.loc[selected.fit_id==fit.fit_id].sort_values('selected_order')
        b=training.loc[(training.year==year)&(training['head']==head)].sort_values('selected_order')
        if a.sample_id.tolist()!=b.sample_id.tolist() or list(map(int,a.target_ticks))!=list(map(int,b.target_ticks)):
            raise ValueError('selected IDs/order/target ticks mismatch')
        width=12 if head=='continuation' else 10 if head=='scaled' else 8
        if [json.loads(v) for v in a.bins_json]!=b[[f'b{i}' for i in range(width)]].to_numpy(int).tolist():
            raise ValueError('selected feature bins mismatch')
        tree=right['model_trees'].loc[(right['model_trees'].year==year)&(right['model_trees']['head']==head)].iloc[0]
        x,y=json.loads(fit.model_json),json.loads(tree.model_json)
        if any(x[k]!=y[k] for k in ('f0','trees','stages','min_leaf','n')):
            raise ValueError('independent32stage tree mismatch')


def compare(own_out,author_out=None):
    own_root=Path(own_out);checked=verify_run(own_root)
    if author_out is None or not Path(author_out).exists():
        return dict(status='DEFERRED',reason='author saved output unavailable',historical_reruns=0)
    other,author=author_archive(author_out)
    if len(author)!=14:
        raise ValueError('fixed14 view inventory mismatch')
    maximum=0.;seen=set()
    for key,a in iter_saved_views(own_root):
        if key not in author or key in seen:
            raise ValueError('fixed14 view inventory mismatch')
        seen.add(key);b=author_view(other,author[key]);name=key[0];left,right=a['tables'],b['tables']
        assert_numeric(left['positions'],right['positions'],['position'],['ticker','bar'],0.)
        maximum=max(maximum,assert_numeric(left['dni'],right['dni'],
            ['net','eksp','vhody','oborot','komissiya'],['ticker','den']))
        for table in ('best5_ranking','best5_selected'):
            assert_numeric(left[table],right[table],['rezultat'],['ticker','vhod'])
        assert_numeric(left['best5_reduced_days'],right['best5_reduced_days'],['net'],['ticker','den'])
        if not close_numbers(a['metrics'],b['metrics']):
            raise ValueError('all6+9 metrics/years/W5/gates mismatch')
        if not name.startswith('control_'):
            candidate(a,b)
        del a,b,left,right
    if seen!=set(author):
        raise ValueError('missing saved view')
    return dict(status='PASS',views=14,actual_calls_per_role=8,exact_models_actions=True,
                max_abs_money_error=maximum,historical_reruns=0,primary=checked['primary'])
