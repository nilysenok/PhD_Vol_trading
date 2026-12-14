"""Сплошное сопоставление двух чтений. Без цен и прогнозов."""
import argparse
from decimal import Decimal
import pandas as pd
from .disclosure_index import ROOT

COLUMNS = dict(id='news_id',ref='ca_reference',time='publication_at_msk',
    known='known_from_date_conservative',ticker='ticker',isin='isin',issue='security_code',
    record='record_date',currency='currency',dps='dps',cancel='is_ca_cancelled_by_this_notice',
    url='url',sha256='html_sha256')


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False)


def normalize(d):
    x = d[list(COLUMNS)].copy()
    x['time'] = pd.to_datetime(x.time).dt.strftime('%Y-%m-%dT%H:%M:%S')
    x['dps'] = x.dps.map(lambda v:Decimal(v) if v else None)
    return x.set_index(['id','isin'],verify_integrity=True).sort_index()


def compare(start,end):
    if not 2016<=start<=end<=2025:
        raise ValueError('Граница описи')
    a = normalize(pd.concat([read(ROOT/f'DVCA_{y}.csv') for y in range(start,end+1)]))
    b = normalize(read(ROOT.parent/f'proverka/region_DVCA_{start}_{end}.csv').rename(
            columns={v:k for k,v in COLUMNS.items()}))
    if not a.index.equals(b.index):
        raise ValueError(a.index.symmetric_difference(b.index).tolist()[:12])
    if not a.equals(b):
        raise ValueError(a.compare(b).head(12).to_string())
    print(start,end,len(a),'PASS')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start',type=int)
    parser.add_argument('end',type=int)
    args = parser.parse_args()
    compare(args.start,args.end)
