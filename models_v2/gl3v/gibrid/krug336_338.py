"""Датированные публикации о выкупе, включая все изменения статуса."""
from functools import lru_cache
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup as init,K,run
from .krug273_275 import regress
from .krug279_281 import news
from .g005_outputs import ROOT,DATA
from .round_report import save


def classify(a):
    key = ['isin','ref']
    a = a.sort_values(['timestamp','id']).copy()
    a['known'] = pd.to_datetime(a.timestamp).dt.normalize()+pd.Timedelta(days=1)
    a = a.drop_duplicates(key+['known'])
    a['kind'] = 336+a.duplicated(key).astype(int)
    first = a.loc[a.kind.eq(336)]
    return pd.concat([a,first.assign(known=first.known+pd.Timedelta(days=252),kind=338)])


@lru_cache(None)
def events():
    root = ROOT/'offers'
    ids = {x['isin']:x['ticker'] for x in json.loads((root/'ISIN17.json').read_text())}
    hashes = {}
    for line in (root/'HTTP_LOG.jsonl').read_text().splitlines():
        r = json.loads(line)
        path = root/r['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError(path)
        hashes[r['path']] = r['sha256']
    rows = []
    for path in (root/'metadata').glob('*/*.json'):
        m = json.loads(path.read_text())
        def get(field):
            return {x['value'] for x in m['status_fields'] if x['field']==field}
        code = get('Код типа корпоративного действия')
        ref = get('Референс корпоративного действия')
        security = set(m['ordinary_isin17_mentions'])
        if code not in ({'BIDS'},{'TEND'}) or len(ref)!=1 or len(security)!=1:
            continue
        isin, = security
        t = m['publication_at_index']
        if t[:10]!=m['body_publication_date']:
            raise ValueError(path)
        rows.append(dict(id=m['news_id'],timestamp=t,body_date=t[:10],isin=isin,ticker=ids[isin],
                         code=code.pop(),ref=int(ref.pop()),html_sha256=hashes[f'raw/{t[:4]}/{path.stem}.html']))
    a = pd.DataFrame(rows).sort_values('id').reset_index(drop=True)
    b = pd.read_csv(ROOT/'proverka/OFFERS_INFORMATION_INDEPENDENT.csv')
    pd.testing.assert_frame_equal(a,b[a.columns].sort_values('id').reset_index(drop=True),check_exact=True)
    return classify(a)


def warmup():
    init()
    events()


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,news(p,events(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'сообщения о выкупе, после full и 2019')


def coverage(n):
    rows = []
    for period in ('full','T2019'):
        for h in (1,5,22):
            p = pd.read_parquet(DATA/f'krug_{n}/H{n}_P22_{period}_h{h}.parquet')
            flag = p[['x1','x2','x3']].ne(0).any(axis=1)
            diff = p[f'H{n}_P22'].ne(p.H152_P22)
            r = p.rv/p.H152_P22
            loss = r-1-np.log(r)
            rows.append(dict(period=period,h=h,signal=flag.sum(),changed=diff.sum(),
                             share=loss[flag].sum()/loss.sum(),limit=loss[flag].sum()/len(p)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    n = int(sys.argv[1])
    save(ROOT/f'deep_{n}/COVERAGE.csv',coverage(n).to_csv(index=False),'--check' in sys.argv)
