"""Pinned inherited standard history boundary and independent clock context."""
import numpy as np
import pandas as pd
from c103_inputs import normalize, standard_days
from c107_independent_features import prepare_context, noon_features


def prepare(frames):
    histories = {t: standard_days(normalize(raw)) for t, raw in frames.items()}
    dates = sorted(set(day for raw in frames.values()
                       for day in pd.DatetimeIndex(raw['vremya']).normalize().unique()))
    return dict(frames=frames, histories=histories, dates=pd.DatetimeIndex(dates),
                primitive=prepare_context(frames))


def levels_on(context, day):
    levels = {}
    for ticker, history in context['histories'].items():
        at = int(history.index.searchsorted(day, side='left'))-1
        if at < 0:
            levels[ticker] = {}
            continue
        row = history.iloc[at]
        p = float(row['P'])
        levels[ticker] = dict(P=p, A=float(row['atr20']), Q0=float(row['vol20']),
            S1=float(row['S1']), S2=float(row['S2']),
            R1=2*p-float(row['low']), R2=p+float(row['high'])-float(row['low']))
    return levels


def clock_rows(context, name):
    result = []
    for day in context['dates']:
        if day.weekday() > 4:
            continue
        levels = levels_on(context, day)
        features = noon_features(context['frames'], levels, day, name.endswith('-3'),
                                 context=context['primitive'])
        for ticker, feature in features.items():
            result.append(dict(feature, ticker=ticker, day=day, levels=levels[ticker]))
    return result
