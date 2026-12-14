"""Доступность планов собраний по исходной публикации."""
import pandas as pd


def active(events,dates):
    days = pd.DatetimeIndex(dates).unique().sort_values()
    e = events[events.status.isin(['plan','cancel','fact','unknown'])].copy()
    for col in ['time','known','plan']:
        e[col] = pd.to_datetime(e[col])
    if not (e.known==e.time.dt.normalize()+pd.Timedelta(days=1)).all():
        raise ValueError('Граница раскрытия')
    if e[['isin','ref','ticker']].isna().any(axis=None):
        raise ValueError('Неполный ключ')
    e = e.sort_values(['time','id'])
    if e.groupby(['isin','ref','time'])[['status','plan']].nunique(dropna=False).gt(1).any(axis=None):
        raise ValueError('Конфликт обновлений')
    rows = []
    for _,g in e.groupby(['isin','ref']):
        pos = g.known.searchsorted(days,side='right')-1
        z = g.iloc[pos[pos>=0]].copy()
        z['date'] = days[pos>=0]
        rows.append(z[z.status.eq('plan')&z.plan.ge(z.date)])
    if not rows:
        return e.iloc[:0].assign(date=pd.NaT)
    return (pd.concat(rows,ignore_index=True).sort_values(['time','id'])
            .drop_duplicates(['ticker','date','plan'],keep='last').reset_index(drop=True))
