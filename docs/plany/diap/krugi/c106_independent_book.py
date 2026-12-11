"""Own C106 source reuse and complete dual/mixture traces plus own book."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import c104_independent_book as B
from c106_independent_signals import prepare,generate
from c106_independent_execution import simulate as unit
from c106_independent_mixture import simulate as mix
from c106_independent_models import alpha_history


def persist(frame,path):
    from c104_artifacts import canonical
    result = frame.copy(deep=True)
    for c in result.select_dtypes(include='object'):
        result[c] = result[c].map(lambda v:canonical(v) if isinstance(v,(dict,list,tuple,np.ndarray)) else v)
    with path.open('xb') as f:result.to_parquet(f,index=False)


class Cache:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(exist_ok=False)
        (self.root/'context').mkdir(exist_ok=False)
        self.contexts={};self.results={}

    def source(self,market,name):
        if name in self.results:return self.results[name]
        location=self.root/name;location.mkdir(exist_ok=False);result={}
        for ticker,raw in sorted(market['bary'].items()):
            if ticker not in self.contexts:
                self.contexts[ticker]=prepare(raw,ticker);context=self.contexts[ticker]
                persist(context['days'].reset_index(),self.root/'context'/(ticker+'_prior_days.parquet'))
                persist(context['standard'].reset_index(),self.root/'context'/(ticker+'_standard.parquet'))
                persist(pd.DataFrame([dict(day=day,**r) for day,r in context['gamma_stats'].items()]),self.root/'context'/(ticker+'_gamma.parquet'))
            generated=generate(raw,name,context=self.contexts[ticker],ticker=ticker)
            real=unit(raw,generated,2015);shadow=unit(raw,generated,2014)
            folder=location/ticker;folder.mkdir(exist_ok=False)
            persist(generated['events'],folder/'source_events.parquet')
            for key,table in generated['aux'].items():persist(table,folder/f'source_{key}.parquet')
            for prefix,execution in [('standalone2015',real),('shadow2014',shadow)]:
                np.save(folder/(prefix+'_position.npy'),execution['position'])
                for key,table in execution.items():
                    if isinstance(table,pd.DataFrame):persist(table,folder/(prefix+'_'+key+'.parquet'))
            result[ticker]=dict(generated=generated,standalone=real,shadow=shadow)
        self.results[name]=result
        return result


def rate_evidence(market,out):
    out.mkdir(exist_ok=False)
    for key,series in market['c105_rate_evidence'].items():
        persist(pd.DataFrame(dict(date=series.index,rate=series.to_numpy())),out/(key+'.parquet'))
    B.write(out/'view.json',dict(view=market['c105_rate_view'],proof=market['c105_rate_proof']))


def centre(market,name,out,cache):
    out.mkdir(exist_ok=False);positions={}
    if not name.endswith('3'):
        items=cache.source(market,name)
        positions={t:r['standalone']['position'] for t,r in items.items()}
        B.write(out/'source_cache.json',dict(policy=name,path=str((cache.root/name).relative_to(out.parent))))
    else:
        one=cache.source(market,name[:2]+'-1');two=cache.source(market,name[:2]+'-2')
        labels=[pd.concat([item[t]['shadow']['campaigns'] for t in sorted(item)],ignore_index=True) for item in (one,two)]
        dates=sorted(set(d for b in market['bary'].values() for d in b.den.unique()))
        alpha=alpha_history(*labels,dates);persist(alpha,out/'global_alpha.parquet')
        for ticker,raw in sorted(market['bary'].items()):
            folder=out/ticker;folder.mkdir(exist_ok=False)
            execution=mix(raw,one[ticker]['shadow'],two[ticker]['shadow'],alpha)
            positions[ticker]=execution['position']
            for key,table in execution.items():
                if isinstance(table,pd.DataFrame):persist(table,folder/(key+'.parquet'))
        B.write(out/'source_cache.json',dict(experts=[name[:2]+'-1',name[:2]+'-2']))
    rate_evidence(market,out/'rate_evidence')
    return dict(views={'primary':B.money_view(market,positions,out/'primary',name[:2])})


def controls(full,standard,original,op,strategy,out):
    result=B.controls(full,standard,original,op,strategy,out)
    for view,market in [('original_unmasked_standard',original),('original_cut_standard',original),
                        ('normalized_cut_standard',standard),('normalized_cut_fullraw',full)]:
        rate_evidence(market,out/view/'rate_evidence')
    return result
