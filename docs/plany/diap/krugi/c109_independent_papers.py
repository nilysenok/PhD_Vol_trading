"""Own passive paper population/cache, no model or author-label dependence."""
import copy
import pandas as pd
from c109_independent_features import prepare,fresh_rows
from c107_independent_papers import build_papers
from c109_independent_teacher import utility
from c109_independent_training import parameter_for


def paper_samples(market,name,parameter=None,*,context=None):
    parameter_for(name,parameter)
    context=prepare(market['bary']) if context is None else context
    alias=name[:3]+('2' if name.endswith('-3') else '1')
    cache=context.setdefault('c109_paper_cache',{})
    if alias not in cache:
        clocks=fresh_rows(context)
        for r in clocks:
            r.setdefault('joint_ready',False)
        values=build_papers(market['bary'],clocks,alias,context['calendar'],market['stavka'])
        cache[alias]=values
    opportunities,samples,days,ledger=copy.deepcopy(cache[alias])
    rename=lambda value:'C109|'+name+str(value)[len(alias):]
    for frame in (samples,days,ledger):
        if 'sample_id' in frame:
            frame['sample_id']=frame.sample_id.map(rename)
    for row in opportunities:
        row['sample_id']=rename(row['sample_id'])
        row.update({'x'+str(i):row['features'][i] if row['features'] is not None else float('nan') for i in range(8)})
        c,a=row['C'],row['levels']['A'];z=row['levels']['P'] if name.startswith('S5') else row['W']
        recovery=not name.endswith('-3')
        row.update(anchor=z,lower=c-a if recovery else z-.5*a,
                   target=z if recovery else z+2*a)
        row['eligible']=bool(c<z) if recovery else bool(z<c<row['target'])
        row['parameter']=parameter_for(name,parameter)
    fields=['eligible','anchor','lower','target','parameter','primitive_ready','joint_ready','reason','P','A','Q0','S2','C','W']+['b'+str(i) for i in range(8)]
    by_id={r['sample_id']:r for r in opportunities}
    for column in fields:
        samples[column]=[by_id[s][column] for s in samples.sample_id]
    samples['centre_id']=name
    samples['namespace']='c109_counterfactual_unit_excess_and_day_utility'
    days=pd.DataFrame(utility(days),columns=list(days.columns)+['active','win','u'])
    totals=days.groupby('sample_id',sort=False).u.sum().to_dict() if len(days) else {}
    samples['U']=pd.array([int(totals[r.sample_id]) if r.status=='closed' else pd.NA
                           for r in samples.itertuples()],dtype='Int64')
    samples['U_ticks']=pd.Series([str(1000000*int(u)) if pd.notna(u) else None for u in samples.U],dtype=object)
    if len(ledger):
        ledger['reason']=ledger.reason.map({'entry_bar':'paper_entry','exit_bar':'paper_exit'})
    return dict(samples=samples,paper_days=days,paper_ledger=ledger,
                opportunities=pd.DataFrame(opportunities),context=context)
