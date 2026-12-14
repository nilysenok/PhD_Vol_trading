"""Явные публикации собраний, только дата внутри фиксированных80."""
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd
from . import puti,div_fakty as DF
from .krug42_44_core import events as original_events

ROOT=puti.REPO/'docs/plany/gibrid/fakty'
FOLDERS=('div_k16','div_k16_dop','div_k17','div_k18','div_k19','div_k19_dop')
COLS=['ticker','sobr_podtv','sobr_publ_data','sobr_publ_vremya','sobr_dps','sobr_reestr','sobr_ist1','sobr_ist2']


@lru_cache(None)
def collect():
    parts=[];manifest=[]
    for folder in FOLDERS:
        for path in sorted((ROOT/folder).glob('PAKET_*.csv')):
            raw=pd.read_csv(path,usecols=COLS,dtype=str).fillna('')
            digest=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
            manifest.append(dict(source=str(path),allowed_columns=','.join(COLS),sha256_normalized=digest))
            parts.append(raw.assign(source=str(path),row=np.arange(2,len(raw)+2)))
    if len(parts)!=16:raise ValueError('Изменился закрытый перечень16 пакетов')
    p=pd.concat(parts,ignore_index=True)
    p['publication']=pd.to_datetime(p.sobr_publ_data,errors='coerce')
    p['record']=pd.to_datetime(p.sobr_reestr,errors='coerce')
    p['amount']=pd.to_numeric(p.sobr_dps.str.replace(',','.',regex=False),errors='coerce')
    valid=pd.to_numeric(p.sobr_podtv,errors='coerce').eq(1)&p.publication.notna()&p.record.notna()&p.amount.gt(0)&(p.sobr_ist1.ne('')|p.sobr_ist2.ne(''))
    valid &= ~(p.ticker.eq('TATN')&p.record.eq('2023-01-10'))
    p=p.loc[valid].copy()
    p.loc[p.ticker.eq('LKOH'),'sobr_publ_vremya']=''
    p.loc[~p.sobr_publ_vremya.str.match(r'^\d{1,2}:\d{2}$'),'sobr_publ_vremya']=''
    p['known']=[DF.izvestno_s(d,t) for d,t in zip(p.publication,p.sobr_publ_vremya)]
    p['amount_adjusted']=[amount*DF.edinicy(t,rec) for amount,t,rec in zip(p.amount,p.ticker,p.record)]
    # Conservative later confirmed publication, never a choice by forecast loss.
    grouped=p.sort_values(['known','source','row'],kind='stable').groupby(['ticker','record','amount_adjusted'],as_index=False,sort=False).last()
    base=original_events().copy()
    if len(base)!=80:raise ValueError('Изменилась фиксированная вселенная80')
    base['agm_known']=pd.NaT
    links=[]
    for i,ev in base.iterrows():
        same=grouped.loc[grouped.ticker.eq(ev.ticker)&grouped.record.eq(ev.record)]
        same=same.loc[(same.amount_adjusted-ev.dps).abs()<=1e-3*abs(ev.dps)]
        if len(same):
            chosen=same.sort_values('known',kind='stable').iloc[-1]
            base.loc[i,'agm_known']=chosen.known
            links.append(dict(ticker=ev.ticker,record=ev.record,rec_dps=ev.dps,publication=chosen.publication,known=chosen.known,source=chosen.source,row=chosen.row,url1=chosen.sobr_ist1,url2=chosen.sobr_ist2))
    universe=base[['ticker','record']].drop_duplicates().assign(in_universe80=True)
    inventory=grouped.merge(universe,on=['ticker','record'],how='left',validate='many_to_one')
    inventory['in_universe80']=inventory.in_universe80.eq(True)
    return base,pd.DataFrame(links),inventory,pd.DataFrame(manifest)


def events():return collect()[0].copy()
