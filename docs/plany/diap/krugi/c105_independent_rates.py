"""Own C105 nominal overlay from preregistered effective-date facts, not PnL."""
import numpy as np
import pandas as pd

FACTS = [('2014-04-25','2014-04-28',.075,.07),
         ('2014-07-25','2014-07-28',.08,.075),
         ('2014-12-11','2014-12-12',.105,.095)]


def apply(source):
    if source.attrs.get('c105_rate_view'):
        raise ValueError('Already adjusted')
    additions = {}
    for decision,effective,announced,old in FACTS:
        dates = pd.date_range(decision,effective)
        indices = source.index.searchsorted(dates,side='right')-1
        if (indices < 0).any() or not (source.to_numpy()[indices] == announced).all():
            raise ValueError('Unexpected base nominal source')
        additions[pd.Timestamp(decision)] = old
        additions[pd.Timestamp(effective)] = announced
    result = source.copy(deep=True)
    for decision,effective,announced,old in FACTS:
        result.loc[(result.index >= decision)&(result.index < effective)] = old
    for when,rate in additions.items():
        result.loc[when] = rate
    return result.sort_index()
