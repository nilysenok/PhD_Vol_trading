"""Public legacy E signals/child trades only; own cut/lift/day/trade/W5 book."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from c109_independent_book import assemble
from c104_book import auxiliary
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c109_independent_rates import attach

VIEWS=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')


def cut(values,times):
    x=np.asarray(values,float);result=x.copy();times=pd.DatetimeIndex(times)
    blocked=False
    for i,time in enumerate(times):
        if time<pd.Timestamp('2015-01-01'):
            result[i]=0.;blocked=x[i]!=0
        elif blocked:
            result[i]=0.
            if x[i]==0:
                blocked=False
    return result


def lift(standard,values,raw):
    a=pd.DatetimeIndex(standard['vremya']);b=pd.DatetimeIndex(raw['vremya']);x=np.asarray(values,float)
    delta=np.r_[x[:1],np.diff(x)]
    if not a[delta!=0].isin(b).all():
        raise ValueError('legacy execution timestamp absent in raw')
    index=a.searchsorted(b,side='right')-1
    return np.array([x[i] if i>=0 else 0. for i in index])


def _view(market,positions,public,trades=None,parent=None):
    market=prepare_market_boundary(market)
    tables=assemble(market,positions,legacy=True,trades=trades)
    extras,info=auxiliary(public);tables.update(extras)
    calendar=pd.DatetimeIndex(sorted(pd.to_datetime(tables['positions'].vremya).dt.normalize().unique()))
    tables['source_calendar']=pd.DataFrame(dict(date=calendar,cal=[1]+[
        (calendar[i]-calendar[i-1]).days for i in range(1,len(calendar))],
        annual_rate=market['stavka'].reindex(calendar).to_numpy(float)))
    return attach(dict(market=market,tables=tables,metadata=dict(potential_events='unavailable_public_E_API',
        transition_journal='executed changes only',internal_rank='public auxiliary only',public_aux=info,
        inherited_auxiliary_from=parent,best5_trade_convention='E_public_child_trades_reference'
        if trades is not None else 'nonzero_position_series',book='own independent day/trade/W5/reducers',
        input_arrays=input_proof(market))))


def control_result(full,standard,original,operation):
    folder=str(Path(__file__).resolve().parents[4]/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0,folder)
    import c_dvizhok as E
    old=E.poschitat(original,operation,s_poziciyami=True)
    new=E.poschitat(standard,operation,s_poziciyami=True)
    positions=lambda market,result:{t:result['pozicii'].loc[result['pozicii'].ticker==t,'poz'].to_numpy()
                                     for t in market['bary']}
    oldx=positions(original,old);newx=positions(standard,new)
    cutold={t:cut(x,original['bary'][t].vremya) for t,x in oldx.items()}
    cutnew={t:cut(x,standard['bary'][t].vremya) for t,x in newx.items()}
    lifted={t:lift(standard['bary'][t],cutnew[t],raw) for t,raw in full['bary'].items()}
    return dict(views={VIEWS[0]:_view(original,oldx,old['sluzhebnoe'],old['sdelki']),
        VIEWS[1]:_view(original,cutold,old['sluzhebnoe'],parent=VIEWS[0]),
        VIEWS[2]:_view(standard,cutnew,new['sluzhebnoe']),
        VIEWS[3]:_view(full,lifted,new['sluzhebnoe'],parent=VIEWS[2])})
