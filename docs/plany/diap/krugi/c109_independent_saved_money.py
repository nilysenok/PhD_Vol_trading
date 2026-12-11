"""Full own6+9 scalar/day/series/W5 verification from saved raw+positions only."""
import math
import numbers
import numpy as np
import pandas as pd
from c109_independent_book import assemble,metrics,best5_tables

REQUIRED_METRICS={'sharpe_ew','dohodnost_pct','ekspoziciya_pct','sdelok_vhodov_v_god',
    'prosadka_pct','dolya_pribylnyh_dnej_pct','sharpe_ew_252','sharpe_den','skos','kurtosis',
    'n_dnej','let','vhodov','dnej_v_pozicii','bumag_s_vhodami','years','R1','R2',
    'without_best5','removed_best5','deviations','mera'}


def close(a,b,atol=2e-12):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(close(a[k],b[k],atol) for k in a)
    if isinstance(a,bool) or isinstance(b,bool):
        return isinstance(a,bool) and isinstance(b,bool) and a==b
    if isinstance(a,numbers.Real) and isinstance(b,numbers.Real):
        return bool(np.isclose(a,b,atol=atol,rtol=0,equal_nan=True))
    return a==b


def market_from(tables):
    frames={t:p.sort_values('bar').reset_index(drop=True) for t,p in tables['positions'].groupby('ticker',sort=True)}
    rate=tables['rate']
    return dict(bary=frames,bumagi=sorted(frames),stavka=pd.Series(rate.rate.to_numpy(float),index=pd.DatetimeIndex(rate.date)))


def compare_frame(expected,actual,keys,fields,*,exact=False):
    if not set(keys+fields).issubset(actual) or expected.duplicated(keys).any() or actual.duplicated(keys).any():
        raise ValueError('financial table keys/schema corrupt')
    a=expected.sort_values(keys).reset_index(drop=True);b=actual.sort_values(keys).reset_index(drop=True)
    if len(a)!=len(b) or not np.array_equal(a[keys].to_numpy(),b[keys].to_numpy()):
        raise ValueError('financial table inventory/key mismatch')
    for field in fields:
        if pd.api.types.is_numeric_dtype(a[field]):
            same=np.allclose(a[field].to_numpy(float),b[field].to_numpy(float),rtol=0,atol=0 if exact else 2e-12,equal_nan=True)
        else:
            same=all((pd.isna(x) and pd.isna(y)) or x==y for x,y in zip(a[field],b[field]))
        if not same:
            raise ValueError('saved financial field differs: '+field)


def verify_money(tables,saved_metrics,strategy,metadata,candidate=False):
    if not REQUIRED_METRICS.issubset(saved_metrics):
        raise ValueError('full6+9/year/AUX metric schema missing')
    market=market_from(tables);positions={t:r.position.to_numpy(float) for t,r in market['bary'].items()}
    for ticker,raw in market['bary'].items():
        if raw.bar.tolist()!=list(range(len(raw))) or raw.vremya.duplicated().any() or not raw.vremya.is_monotonic_increasing:
            raise ValueError('financial raw bar coverage/order corrupt')
    reference=metadata.get('best5_trade_convention')=='E_public_child_trades_reference'
    own=assemble(market,positions,legacy=not candidate,trades=tables['trades'] if reference else None)
    compare_frame(own['dni'],tables['dni'],['ticker','den'],['net','eksp','vhody','oborot','komissiya'])
    compare_frame(own['ledger'],tables['ledger'],['ticker','bar'],['timestamp','old_x','x','delta_x','fee'],exact=True)
    if not reference:
        compare_frame(own['trades'],tables['trades'],['trade_id'],['ticker','vhod','vyhod','ves','barov','rezultat'])
    w5=best5_tables(own['dni'],tables['trades'])
    for key in ('best5_ranking','best5_selected'):
        compare_frame(w5[key],tables[key],['rank'],['trade_id','ticker','vhod','rezultat','removed'])
    compare_frame(w5['best5_reduced_days'],tables['best5_reduced_days'],['ticker','den'],['net','eksp','vhody'])
    measured=metrics(market,tables,strategy)
    if not close(measured,saved_metrics):
        raise ValueError('saved full metric values/keyset differ from own reducers')
    return measured
