"""Дневные состояния только по проверенным годам архива."""
import argparse
import hashlib
import json

import pandas as pd

from .meetings_index import ROOT
from .meetings_state import active

FIELDS = 'date ticker plan isin ref code id known'.split()
YEARS = tuple(range(2014,2026))


def checked(year):
    if year not in YEARS:
        raise ValueError('Год вне описи')
    check = json.loads((ROOT.parent/'proverka'/f'meetings_CHECK_{year}.json').read_text())
    path = ROOT/f'READ_{year}.csv'
    if check['status']!='PASS' or check['year']!=year:
        raise ValueError('Нет независимой проверки')
    for file,key in [(path,'READ_sha256'),(ROOT/f'manifest_{year}.json','manifest_sha256')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=check[key]:
            raise ValueError('Изменение описи')
    a = pd.read_csv(path,dtype={'ref':str,'id':'int64'})
    if len(a)!=check['READ_rows'] or not pd.to_datetime(a.time).dt.year.eq(year).all():
        raise ValueError('Покрытие')
    return a


def timeline(events,last):
    if pd.Timestamp(last)>pd.Timestamp('2026-02-03'):
        raise ValueError('Конец диапазона')
    if events.id.duplicated().any():
        raise ValueError('Дубли документов')
    days = pd.date_range('2014-01-01',last)
    result = active(events,days)[FIELDS].sort_values(FIELDS[:3]).reset_index(drop=True)
    if not (result.known.le(result.date)&result.plan.ge(result.date)).all():
        raise ValueError('Хронология')
    return result


def build(check):
    e = pd.concat([checked(y) for y in YEARS],ignore_index=True)
    result = timeline(e,'2026-02-03')
    for end in ('2016-12-31','2018-12-31','2019-12-31','2022-12-31'):
        past = timeline(e[e.known<=end],end)
        pd.testing.assert_frame_equal(past,result[result.date<=end],check_exact=True)
    path = ROOT/'ACTIVE.csv'
    text = result.to_csv(index=False,date_format='%Y-%m-%d')
    if check or path.exists():
        if text!=path.read_text():
            raise ValueError('Проверка календаря')
    else:
        with path.open('x') as out:
            out.write(text)
    print(len(result),result.ticker.nunique(),result.id.nunique())


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    build(cli.parse_args().check)
