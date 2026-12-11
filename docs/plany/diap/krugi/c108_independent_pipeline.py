"""Independent C108 labels→yearly32trees→actions→contract books, explicit ETL."""
import json
import pandas as pd
from c108_independent_papers import build
from c108_independent_training import annual
from c108_independent_execution import execute
from c108_independent_book import assemble

NAMES=('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')
R_YEARS=tuple(range(2015,2022))


def flat_rows(records):
    result=[]
    for r in records:
        row={k:v for k,v in r.items() if k not in ('features','targets','exit_day')}
        if r.get('features') is not None:
            row.update({'x'+str(i):float(v) for i,v in enumerate(r['features'])})
        row.update({'target_'+k:str(v) for k,v in r.get('targets',{}).items()})
        if 'exit_day' in r:
            row.update({'exit_day_'+k:v for k,v in r['exit_day'].items()})
        result.append(row)
    return pd.DataFrame(result)


def model_tables(models):
    fits=[];selected=[];trees=[];trace=[]
    for year,heads in models.items():
        for head,f in heads.items():
            key=f'{year}:{head}'
            fits.append(dict(year=year,head=head,fit_id=key,valid=f['valid'],reason=f['reason'],n=f['n'],
                model_json=json.dumps(f['model'],sort_keys=True,separators=(',',':'))))
            for i,sample in enumerate(f['selected_ids']):
                row=dict(fit_id=key,year=year,head=head,selected_order=i,sample_id=sample)
                if f['valid']:
                    row.update(target_ticks=str(f['target_ticks'][i]),bins_json=json.dumps(f['bins'][i]))
                selected.append(row)
            if f['valid']:
                trees.extend(dict(fit_id=key,stage=i,tree_json=json.dumps(tree,sort_keys=True)) for i,tree in enumerate(f['model']['trees']))
                trace.extend(trace_row(r,key) for r in f['model']['trace'])
    selected_columns=['fit_id','year','head','selected_order','sample_id','target_ticks','bins_json']
    return dict(model_fits=pd.DataFrame(fits),model_selected=pd.DataFrame(selected,columns=selected_columns),
                model_trees=pd.DataFrame(trees),model_trace=pd.DataFrame(trace))


def trace_row(row,fit_id):
    result=dict(row,fit_id=fit_id)
    for key in ('sum','residual_sum','gain_numerator','gain_denominator','leaf'):
        if key in result:
            if type(result[key]) is not int:
                raise ValueError('arbitrary integer trace must not start from float')
            result[key]=str(result[key])
    return result


def central_result(market,name,*,parameter=None,ablation=False,years=None):
    if name not in NAMES:
        raise ValueError('unknown C108 centre')
    population=build(market,name,ablation=ablation);models=annual(population,name,years,ablation)
    if not models:
        raise ValueError('at least one declared policy year>=2015 required')
    executed,predictions=execute(market,population,models,name,parameter,ablation)
    positions={t:r['position'] for t,r in executed.items()}
    tables=assemble(market,positions)
    tables.update(model_tables(models),paper_campaigns=flat_rows(population['papers']),
        paper_days=pd.DataFrame(population['days']),continuation_nodes=flat_rows(population['nodes']),
        model_predictions=predictions)
    for key in ('campaigns','ledger','states'):
        parts=[]
        for ticker,result in executed.items():
            frame=result[key].copy();frame['ticker']=ticker;parts.append(frame)
        tables[key]=pd.concat(parts,ignore_index=True)
    opportunities=[]
    for r in population['opportunities']:
        row={k:v for k,v in r.items() if k not in ('features','levels','peer_ids')}
        row['peer_ids']=json.dumps(r['peer_ids']);row['levels']=json.dumps(r.get('levels',{}))
        if r['features'] is not None:
            row.update({'x'+str(i):v for i,v in enumerate(r['features'])})
        opportunities.append(row)
    tables['events']=pd.DataFrame(opportunities)
    calendar=population['context']['calendar'];gap=[1]+[(calendar[i]-calendar[i-1]).days for i in range(1,len(calendar))]
    tables['source_calendar']=pd.DataFrame(dict(date=calendar,cal=gap,annual_rate=market['stavka'].reindex(calendar).to_numpy()))
    return dict(views={'primary':dict(tables=tables,market=market,metadata=dict(
        contract='C108',implementation='independent',name=name,policy_years=list(models),
        parameter=parameter,ablation=ablation,teacher='own paired UNIT_EXCESS/N/D',
        inherited_ETL='c103_inputs.normalize/standard_days; no author signals/fit/teacher/book'))})
