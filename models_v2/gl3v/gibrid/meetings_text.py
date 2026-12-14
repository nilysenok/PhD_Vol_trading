"""Доступность сведений о собрании в момент публикации."""
import hashlib
from bs4 import BeautifulSoup
import pandas as pd

from .meetings_index import ROOT, file

TERMS = ['повест','дивиденд','выкуп','капитал','реорганиз']


def parse(body,sha):
    if hashlib.sha256(body).hexdigest()!=sha:
        raise ValueError('Хеш')
    main = BeautifulSoup(body,'html.parser').select_one('.detail-news')
    text = main.get_text(' ',strip=True).lower()
    data = [[' '.join(c.stripped_strings) for c in r.find_all(['td','th'],recursive=False)]
            for r in main.select('tr')]
    def field(name):
        vals = {' '.join(b.split()) for a,b in (r for r in data if len(r)==2) if a==name and b}
        if len(vals)>1:
            raise ValueError(name)
        return next(iter(vals),'')
    return [int(t in text) for t in TERMS]+[field('Форма проведения собрания'),field('Дата фиксации')]


def read():
    rows = []
    for y in range(2014,2026):
        a = pd.read_csv(ROOT/f'READ_{y}.csv').query("status=='plan'")
        for r in a.itertuples():
            rows.append([y,r.id]+parse(file(y,r.id).read_bytes(),r.sha256))
    return pd.DataFrame(rows,columns=['year','id',*TERMS,'form','record'])


if __name__=='__main__':
    df = read()
    path = ROOT/'TEXT.csv'
    if path.exists():
        assert path.read_text()==df.to_csv(index=False)
    else:
        df.to_csv(path,index=False,mode='x')
    print(df[TERMS].sum(),df.form.value_counts(),df.record.ne('').sum())
