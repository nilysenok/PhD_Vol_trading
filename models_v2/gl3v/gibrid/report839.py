"""Frozen839 DEEP_PLAN attribution after release; never creates a forecast."""
import json
import sys
import numpy as np
import pandas as pd
from .input839 import ROOT
from .evaluate839 import REFS, RULES
from .analysis839 import components, cost, grouped_profiles, identities

OUT = ROOT / 'deep_839'


def run(check=False):
    validation = json.loads((ROOT / 'review_839/quality_validation.json').read_text())
    assert validation['passed'] is True, 'independent quality required before fixed attribution'
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    decisions = pd.read_csv(OUT / 'decision.csv')
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    assert len(ledger) == 864 and len(decisions) == 6
    from .screen591 import source
    from .pair591 import labels
    frames = {tag: source(f'{year}-12-31') for tag, year in (('full', 2016), ('T2019', 2018))}
    lookup = ledger.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    annual = lookup[~lookup.index.get_level_values('block').str.contains('Q')]
    tables = {name: [] for name in ('direction_cost', 'profile_days', 'profile_totals', 'component_gain',
        'borrowed_gain', 'query_identity', 'delta_norms', 'rank_spectra', 'source_coverage', 'source_state',
        'concentration', 'daily_extremes', 'target_extremes', 'name_gain')}
    target_map = {}
    for tag, year in (('full', 2016), ('T2019', 2018)):
        blocks = [f'{y}Q{j}' for y in range(2015, year) for j in (1, 2, 3, 4)]+[str(year)]
        for block in blocks:
            for h in (1, 5, 22):
                key = dict(branch=tag, block=block, h=h)
                with np.load(ROOT / 'early_839' / f'{tag}_{block}_{h}.npz', allow_pickle=False) as a, np.load(
                        ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz', allow_pickle=False) as old:
                    y, parent, ok = old['y'], old['L_J'], old['y'] > 0
                    w = np.broadcast_to(1./(17*ok.sum(0)), y.shape)
                    forecasts = dict(zip(RULES, a['forecasts']))
                    identity_rows, norms = identities(a)
                    tables['query_identity'].extend(dict(**key, **row) for row in identity_rows)
                    for i, name in enumerate(a['names']):
                        tables['delta_norms'].append(dict(**key, ticker=name, active=int(a['active'][i]),
                            delta_norm=float(norms[i]), rank_pass=int(a['rank_pass']), fitted_S=int(a['fitted'][1]),
                            rows=int(a['counts'][i]), q_states=int(a['q_counts'][i]), vintages=int(a['vintage_counts'][i]),
                            query_private_ready=int(a['private_ready'][:, i].sum())))
                    for field in ('nuisance_singular_values', 'augmented_singular_values', 'residual_singular_values'):
                        for j, value in enumerate(a[field]):
                            tables['rank_spectra'].append(dict(**key, kind=field, index=j, sigma=float(value),
                                reference=float(a['reference']), tolerance=float(a['tolerance'])))
                    tables['source_coverage'].append(dict(**key, m=int(a['m']), D=int(a['D']), rank=int(a['rank']),
                        rank_required=int(a['required_rank']), rank_pass=int(a['rank_pass']),
                        donor_vintages=len(np.unique(a['train_source_vintage'][a['selected']])),
                        query_vintages=len(np.unique(a['query_source_vintage'])),
                        common_only=int(a['common_only'].sum()), fallback=int(a['fallback'].sum())))
                    masks = {'common_only': a['common_only'], 'private': a['eligible'] & a['active'][None, :], 'fallback': a['fallback']}
                    for rule in RULES:
                        b = np.log(forecasts[rule]/parent)
                        rho = np.divide(y, parent, out=np.ones_like(y), where=ok)
                        gain = np.where(ok, -w*(rho*np.expm1(-b)+b), 0.)
                        for state, mask in masks.items():
                            tables['borrowed_gain'].append(dict(**key, rule=rule, state=state,
                                issued_rows=int(mask.sum()), assessed_rows=int((mask & ok).sum()), gain=float(gain[mask].sum())))
                    if 'Q' in block:
                        continue
                    _, targets = labels(frames[tag], a['query_s'], list(a['names']), h)
                    assert not np.isnat(targets[ok]).any(), 'assessed target must have an exact raw personal date'
                    for s, vintage, target in zip(a['query_s'], a['query_source_vintage'], targets):
                        target_map[(tag, block, h, str(s))] = (str(vintage), target, a['names'])
                    comparisons = dict(forecasts, L_J=parent)
                    comparisons.update({rule: old[rule] for rule in ('XP', 'T0', 'C_J', 'D', 'R')})
                    for folder, selections in (('early_835', [('F835', 1)]), ('early_837', [('V837', 2)]),
                            ('early_838', [('N838', 0), ('A838', 1), ('K838', 3)])):
                        with np.load(ROOT / folder / f'{tag}_{block}_{h}.npz', allow_pickle=False) as reference:
                            comparisons.update({name: reference['forecasts'][i] for name, i in selections})
                    pairs = [('I', 'C')]+[('S', reference) for reference in REFS]
                    for candidate, control in pairs:
                        pair = candidate+'_minus_'+control
                        values = cost(y, comparisons[candidate], comparisons[control], w, ok)
                        np.testing.assert_allclose(values['ordinary_delta'], lookup.loc[(tag, block, h), candidate]-lookup.loc[(tag, block, h), control], atol=1.e-11, rtol=0.)
                        logratio = np.log(comparisons[candidate]/comparisons[control])
                        ratio = np.divide(y, comparisons[control], out=np.ones_like(y), where=ok)
                        name_gains = np.where(ok, -w*(ratio*np.expm1(-logratio)+logratio), 0.).sum(0)
                        np.testing.assert_allclose(name_gains.sum(), -values['ordinary_delta'], atol=1.e-11, rtol=0.)
                        tables['name_gain'].extend(dict(**key, pair=pair, ticker=str(name), gain=float(gain),
                            assessed_rows=int(ok[:, i].sum()), positive=int(gain > 0)) for i, (name, gain) in enumerate(zip(a['names'], name_gains)))
                        tables['direction_cost'].append(dict(**key, pair=pair, positive_names=int((name_gains > 0).sum()), **values))
                        for grouping, groups in (('s', np.broadcast_to(a['query_s'][:, None], y.shape)), ('v', targets)):
                            rows = grouped_profiles(y, comparisons[candidate], comparisons[control], w, ok, groups)
                            tables['profile_days'].extend(dict(**key, pair=pair, grouping=grouping, **row) for row in rows)
                            totals = {field: sum(row[field] for row in rows) for field in ('ordinary', 'profile', 'scale')}
                            np.testing.assert_allclose(totals['ordinary'], values['ordinary_delta'], atol=1.e-11, rtol=0.)
                            tables['profile_totals'].append(dict(**key, pair=pair, grouping=grouping, **totals))
                    for rule in ('I', 'S', 'K'):
                        fields = components(a, rule)
                        b = np.log(forecasts[rule]/parent)
                        fields['cap'] = b-sum(fields.values())
                        gains = {name+'_linear_gain': float(np.sum(w[ok]*(rho[ok]-1)*value[ok])) for name, value in fields.items()}
                        value = cost(y, forecasts[rule], parent, w, ok)
                        np.testing.assert_allclose(sum(gains.values()), value['linear_gain'], atol=1.e-11, rtol=0.)
                        tables['component_gain'].append(dict(**key, rule=rule, **gains, **value))
                    selected_days = days[(days.branch == tag) & (days.block == block) & (days.h == h)]
                    for vintage in np.unique(a['query_source_vintage']):
                        take = a['query_source_vintage'] == vintage
                        dates = set(a['query_s'][take].astype(str))
                        for control, group in selected_days.groupby('control'):
                            part = group[group.date.isin(dates)]
                            tables['source_state'].append(dict(**key, control=control, vintage=str(vintage),
                                issued_origins=int(take.sum()), assessed_rows=int(ok[take].sum()), gain=float(part.gain.sum())))
    for (tag, block, h, control), group in days.groupby(['branch', 'block', 'h', 'control']):
        total, top = float(group.gain.sum()), np.sort(group.gain.to_numpy())[::-1]
        tables['concentration'].append(dict(branch=tag, block=block, h=h, control=control, gain=total,
            positive_days=int((group.gain > 0).sum()), days=len(group), top_day_gain=float(top[0]),
            without_best_day=float(total-top[0]), without_best_five=float(total-top[:5].sum())))
        for tail, ascending in (('best', False), ('worst', True)):
            for rank, (_, row) in enumerate(group.sort_values('gain', ascending=ascending).head(5).iterrows(), 1):
                vintage, targets, names = target_map[(tag, block, h, str(row['date']))]
                tables['target_extremes'].extend(dict(branch=tag, block=block, h=h, control=control, tail=tail,
                    rank=rank, origin=str(row['date']), ticker=str(name), target=str(target),
                    target_known=int(not np.isnat(target))) for name, target in zip(names, targets))
                known = targets[~np.isnat(targets)]
                values, counts = np.unique(known, return_counts=True)
                best = int(counts.argmax()) if len(counts) else None
                tables['daily_extremes'].append(dict(branch=tag, block=block, h=h, control=control, tail=tail,
                    rank=rank, date=str(row['date']), gain=float(row.gain), source_vintage=vintage,
                    target_mode=str(values[best]) if best is not None else '', target_mode_names=int(counts[best]) if best is not None else 0,
                    target_unique_dates=len(values), target_known_names=len(known)))
    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    tables['summary'] = annual[['S', 'L_J', 'C', 'I', 'K', 'V837', 'F835']].reset_index()
    from .narrative839 import render
    payload = {name+'.csv': frame.to_csv(index=False).encode() for name, frame in tables.items()}
    payload['ANALIZ.md'] = render(tables, decisions).encode()
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: fixed839 attribution; no new fit/forecast/step/selection')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        from .analysis839 import self_test
        self_test()
    else:
        run('--check' in sys.argv)
