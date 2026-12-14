"""Independent two-factor reconstruction from card K81–83; imports only old audit code."""
from functools import lru_cache
import json
import numpy as np
import pandas as pd
import importlib.util
from pathlib import Path

sp = importlib.util.spec_from_file_location('audit_shared_78', Path(__file__).with_name('krugi75_77.py'))
old = importlib.util.module_from_spec(sp)
sp.loader.exec_module(old)
state, DOC = old.state, old.DOC
BASE = ['d1', 'd5', 'd22', 'logB']
INTRADAY = ['am', 'pm', 'down', 'jump_share']
EXTRA = {78: ([], []), 79: (['q', 'breadth'], INTRADAY),
         80: (['M_'+c for c in INTRADAY]+['joint'], ['rel_m', 'rel_q', 'rel_down'])}
NUMERICAL = {}


@lru_cache(None)
def all_design(end):
    raw = state.source(end).loc[lambda p: p.date.ge('2014-01-01')]
    # Construct every paper's features on every query date before target filtering.
    keys = pd.MultiIndex.from_product([sorted(raw.ticker.unique()), sorted(raw.date.unique())], names=['ticker', 'date']).to_frame(index=False)
    x = state.design(raw, keys)
    med = x.groupby('date')[BASE+INTRADAY].median().fillna(0).add_prefix('market_')
    x = x.merge(med, on='date', validate='many_to_one')
    x['market_down_d1'] = x.market_down*x.market_d1
    return x


def feature_rows(keys, end):
    return keys[['ticker', 'date']].merge(all_design(end), on=['ticker', 'date'], validate='one_to_one')


def equations(frame, n):
    individual, market = frame.copy(), frame.drop_duplicates('date').copy()
    for column in BASE:
        individual[column] = frame[column]-frame['market_'+column]
        market[column] = market['market_'+column]
    for column in INTRADAY:
        market[column] = market['market_'+column]
    individual['d1_market'] = individual.d1*frame.market_d1
    individual['d1_q'] = individual.d1*frame.q
    individual['d1_down'] = individual.d1*frame.down
    for column in INTRADAY:
        market['M_'+column] = market[column]
    market['joint'] = market.market_down_d1
    individual['rel_m'], individual['rel_q'], individual['rel_down'] = individual.d1_market, individual.d1_q, individual.d1_down
    # These are equation offsets, not replacement of observed B in the original rows.
    individual['B'], market['B'] = 1., 1.
    return market, individual


def train_rows(end, h):
    p = old.training(end, h)
    x = feature_rows(p[['ticker', 'date']], end)
    return x.merge(p[['ticker', 'date', 'tp', 'y']], on=['ticker', 'date'], validate='one_to_one')


class TwoFactors:
    def __init__(self, rows, n, specification):
        self.n = n
        ratio = rows.y/rows.B
        response = pd.DataFrame({'date': rows.date, 'r': ratio.to_numpy()})
        if specification == 'A': g = response.groupby('date').r.mean()
        elif specification == 'B': g = response.groupby('date').r.median()
        else: g = np.exp(np.log(response.r).groupby(response.date).mean())
        market, individual = equations(rows, n)
        market['y'] = market.date.map(g)
        individual['y'] = ratio.to_numpy()/rows.date.map(g).to_numpy()
        self.market = state.fit(market, EXTRA[n][0], 66)
        self.individual = state.fit(individual, EXTRA[n][1], 66)
        self.equation_frames = market, individual
        self.last_tp = rows.tp.max()

    def freeze_verified(self, frozen):
        maximum_beta, maximum_gradient = 0., 0.
        for frame, extra, own, saved in zip(self.equation_frames, EXTRA[self.n],
                                           (self.market, self.individual), frozen):
            assert own['columns'] == saved['columns'] and own['count'] == saved['count']
            for key in ('mean', 'scale'):
                np.testing.assert_allclose(own[key], saved[key], rtol=2e-12, atol=2e-13)
            np.testing.assert_allclose(own['beta'], saved['beta'], rtol=2e-6, atol=2e-7)
            maximum_beta = max(maximum_beta, float(np.max(abs(own['beta']-saved['beta']))))
            raw = frame[saved['columns']].fillna(0).to_numpy()
            x = np.column_stack([np.ones(len(raw)), np.clip((raw-saved['mean'])/saved['scale'], -5, 5)])
            beta = np.asarray(saved['beta'])
            ratio = (frame.y/frame.B).to_numpy()
            margin = np.einsum('ij,j->i', x, beta)
            gradient = np.einsum('ij,i->j', x, 1-ratio*np.exp(-margin))/len(x)+np.r_[0., .02*beta[1:]]
            maximum_gradient = max(maximum_gradient, float(np.max(abs(gradient))))
            assert np.max(abs(gradient)) < 2e-9
        stats = NUMERICAL.setdefault(self.n, dict(max_beta_difference=0., max_stored_gradient=0.))
        stats['max_beta_difference'] = max(stats['max_beta_difference'], maximum_beta)
        stats['max_stored_gradient'] = max(stats['max_stored_gradient'], maximum_gradient)
        self.market, self.individual = frozen
        return self

    def predict(self, query):
        end = str(query.date.max().date())
        x = feature_rows(query[['ticker', 'date']], end)
        market, individual = equations(x, self.n)
        gh = pd.Series(state.signal(market, self.market), index=market.date)
        rh = state.signal(individual, self.individual)
        result = x.B.to_numpy()*x.date.map(gh).to_numpy()*rh
        result[~np.isfinite(x[BASE]).all(axis=1).to_numpy() | ~x.B.gt(0).to_numpy()] = np.nan
        return result


def selection(n):
    frozen = json.loads((DOC/f'krug_{n}/SELECTION.json').read_text())
    output = {}
    for period, year in [('full', 2016), ('T2019', 2018)]:
        totals, fitted = dict.fromkeys('ABC', 0.), {}
        for h in (1, 5, 22):
            p = train_rows(f'{year}-12-31', h)
            tr = old.remove_splits(p.loc[p.tp.dt.year.lt(year)])
            va = p.loc[p.tp.dt.year.eq(year) & p.date.dt.year.eq(year)].reset_index(drop=True)
            assert tr.tp.max() < va.date.min()
            for name in 'ABC':
                model = TwoFactors(tr, n, name)
                fitted[h, name] = model
                value = old.qlike(va, model.predict(va))
                record = next(v for v in frozen[period]['validation'] if v['h'] == h and v['spec'] == name)
                np.testing.assert_allclose(value, record['m17'], rtol=2e-6, atol=2e-7)
                assert record['n'] == len(va)
                totals[name] += value
        chosen = next(name for name in 'ABC' if totals[name] <= min(totals.values())+1e-10)
        assert chosen == frozen[period]['chosen']
        for name in 'ABC':
            np.testing.assert_allclose(totals[name], frozen[period]['totals'][name], rtol=2e-6, atol=2e-7)
        output[period] = {}
        for h in (1, 5, 22):
            model = (TwoFactors(old.remove_splits(train_rows('2016-12-31', h)), n, chosen)
                     if period == 'full' else fitted[h, chosen])
            output[period][h] = model.freeze_verified(frozen[period]['models'][str(h)])
        print(n, period, 'independent factor validation and chosen family PASS', flush=True)
    print(n, 'independent optimum versus frozen coefficients', NUMERICAL[n], flush=True)
    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rounds', nargs='*', type=int, default=[78, 79, 80])
    parser.add_argument('--selection-only', action='store_true')
    args = parser.parse_args()
    # Reuse table/key/statistic checks of the independent prior audit, replacing only S.
    old.early_selection = selection
    for n in args.rounds:
        (selection if args.selection_only else old.audit)(n)
