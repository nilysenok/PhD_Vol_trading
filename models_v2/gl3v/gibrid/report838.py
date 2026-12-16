"""Fixed R1 attribution after quality release. No new forecasts or fitted steps."""
import sys
import numpy as np
import pandas as pd
from .input838 import ROOT
from .diagnostic833 import profile

OUT = ROOT / 'deep_838'
RULES = ('N', 'A', 'V', 'K')
REFS = ('XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'F835', 'V837', 'N', 'A', 'K')


def components(a, k):
    model, width = min(k, 2), (1, 4, 6, 6)[k]
    shared, private = np.zeros(a['query_LJ'].shape), np.zeros(a['query_LJ'].shape)
    t, i = np.where(a['eligible'])
    q = a['query_q'][t] if k != 3 else np.broadcast_to(a['q0'], (len(t), 2))
    basis = np.column_stack((np.ones(len(t)), a['query_c'][t], q))
    shared[t, i] = np.einsum('np,p->n', basis[:, :width], a['beta_shared'][model, :width], optimize=False)
    t, i = np.where(a['eligible'] & a['active'][None, :])
    private[t, i] = np.einsum('np,np->n', a['query_z'][t, i], a['beta_private'][model, i], optimize=False)
    np.testing.assert_allclose((shared+private)[a['eligible']], a['uncapped'][k][a['eligible']], atol=1.e-11, rtol=0.)
    return shared, private


def run(check=False):
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    decisions = pd.read_csv(OUT / 'decision.csv')
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    assert len(ledger) == 702 and len(decisions) == 6, 'quality must be released before fixed attribution'
    from .screen591 import source
    from .pair591 import labels
    raw_frames = {tag: source(f'{year}-12-31') for tag, year in (('full', 2016), ('T2019', 2018))}
    lookup = ledger.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    annual = lookup[~lookup.index.get_level_values('block').str.contains('Q')]
    summary = annual[['V', 'L_J', 'F835', 'V837', 'N', 'A', 'K']].copy()
    concentration, extremes, source_by_issue, targets_by_issue = [], [], {}, {}
    for (tag, block, h, control), frame in days.groupby(['branch', 'block', 'h', 'control']):
        gain, top = frame.gain.to_numpy(), np.sort(frame.gain.to_numpy())[::-1]
        total = float(gain.sum())
        np.testing.assert_allclose(total, lookup.loc[(tag, block, h), control]-lookup.loc[(tag, block, h), 'V'], atol=1.e-12)
        concentration.append(dict(branch=tag, block=block, h=h, control=control, gain=total,
            positive_days=int((gain > 0).sum()), days=len(gain), top_day_gain=float(top[0]),
            without_best_day=float(total-top[0]), without_best_five=float(total-top[:5].sum())))
        for label, ascending in (('best', False), ('worst', True)):
            for rank, (_, row) in enumerate(frame.sort_values('gain', ascending=ascending).head(5).iterrows(), 1):
                extremes.append(dict(branch=tag, block=block, h=h, control=control,
                    tail=label, rank=rank, date=str(row['date']), gain=float(row['gain'])))
    profiles, control_profiles, costs, component_rows, borrowed, identities, clamp_rows, coverage, states = [], [], [], [], [], [], [], [], []
    for tag, year in (('full', 2016), ('T2019', 2018)):
        blocks = [f'{y}Q{q}' for y in range(2015, year) for q in (1, 2, 3, 4)] + [str(year)]
        for block in blocks:
            for h in (1, 5, 22):
                with np.load(ROOT / 'early_838' / f'{tag}_{block}_{h}.npz') as a, np.load(
                        ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old, np.load(
                        ROOT / 'early_837' / f'{tag}_{block}_{h}.npz') as previous:
                    np.testing.assert_array_equal(a['query_s'], old['s'])
                    np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
                    y, parent = old['y'], old['L_J']
                    if 'Q' not in block:
                        _, target_dates = labels(raw_frames[tag], a['query_s'], list(a['names']), h)
                        for date, vintage in zip(a['query_s'], a['query_source_vintage']):
                            source_by_issue[(tag, block, h, str(date))] = str(vintage)
                        for date, targets in zip(a['query_s'], target_dates):
                            targets_by_issue[(tag, block, h, str(date))] = targets
                    ok = y > 0
                    w = np.broadcast_to(1./(17*ok.sum(0)), y.shape)
                    rho = np.divide(y, parent, out=np.ones_like(y), where=ok)
                    forecasts = dict(zip(RULES, a['forecasts']))
                    eligible = a['eligible']
                    t, i = np.where(eligible)
                    delta = np.einsum('nq,q->n', a['query_q'][t]-a['q0'], a['beta_shared'][2, 4:6], optimize=False)
                    error = abs(a['uncapped'][2, t, i]-a['uncapped'][3, t, i]-delta)
                    assert error.max(initial=0.) <= 1.e-11
                    identities.append(dict(branch=tag, block=block, h=h, eligible=int(eligible.sum()),
                        max_raw_identity_error=float(error.max(initial=0.))))
                    groups = {'common_only': a['common_only'], 'private': eligible & a['active'][None, :],
                              'fallback': a['fallback']}
                    for k, rule in enumerate(RULES):
                        b = np.log(forecasts[rule]/parent)
                        gain = np.where(ok, -w*(rho*np.expm1(-b)+b), 0.)
                        aggregate = 0.
                        for label, mask in groups.items():
                            value = float(gain[mask].sum()); aggregate += value
                            borrowed.append(dict(branch=tag, block=block, h=h, rule=rule, state=label,
                                assessed_rows=int((mask & ok).sum()), issued_rows=int(mask.sum()), gain=value))
                        np.testing.assert_allclose(aggregate, lookup.loc[(tag, block, h), 'L_J']-
                            lookup.loc[(tag, block, h), rule], atol=1.e-11, rtol=0.)
                        if 'Q' in block:
                            continue
                        shared, private = components(a, k)
                        correction = b-shared-private
                        common_gain = float(np.sum(w[ok]*(rho[ok]-1)*shared[ok]))
                        private_gain = float(np.sum(w[ok]*(rho[ok]-1)*private[ok]))
                        correction_gain = float(np.sum(w[ok]*(rho[ok]-1)*correction[ok]))
                        convex_cost = float(np.sum(w[ok]*rho[ok]*(np.expm1(-b[ok])+b[ok])))
                        actual = convex_cost-common_gain-private_gain-correction_gain
                        np.testing.assert_allclose(actual, lookup.loc[(tag, block, h), rule]-
                            lookup.loc[(tag, block, h), 'L_J'], atol=1.e-11, rtol=0.)
                        component_rows.append(dict(branch=tag, block=block, h=h, rule=rule,
                            shared_linear_gain=common_gain, private_linear_gain=private_gain,
                            cap_linear_gain=correction_gain, convex_cost=convex_cost, ordinary_delta=actual,
                            at_cap=int((abs(a['uncapped'][k][eligible]) > .5).sum()),
                            mean_abs_shared=float(abs(shared[eligible]).mean()),
                            mean_abs_private=float(abs(private[eligible]).mean())))
                        pieces = [profile(w[d, ok[d]], rho[d, ok[d]], y[d, ok[d]]/forecasts[rule][d, ok[d]],
                            b[d, ok[d]]) for d in range(len(y)) if ok[d].any()]
                        totals = {field: sum(row[field] for row in pieces) for field in ('ordinary', 'profile', 'scale')}
                        np.testing.assert_allclose(totals['ordinary'], actual, atol=1.e-11, rtol=0.)
                        profiles.append(dict(branch=tag, block=block, h=h, rule=rule, grouping='s', **totals))
                    if 'Q' in block:
                        continue
                    comparisons = dict(forecasts, L_J=parent, V837=previous['forecasts'][2])
                    comparisons.update({rule: old[rule] for rule in ('XP', 'T0', 'C_J', 'D', 'R')})
                    with np.load(ROOT / 'early_835' / f'{tag}_{block}_{h}.npz') as old835:
                        comparisons['F835'] = old835['forecasts'][1]
                    pairs = [('A', 'N'), ('N', 'L_J')]+[('V', control) for control in REFS]
                    for candidate, control in pairs:
                        b = np.log(comparisons[candidate][ok]/comparisons[control][ok])
                        r = y[ok]/comparisons[control][ok]
                        linear = float(np.sum(w[ok]*(r-1)*b))
                        convex = float(np.sum(w[ok]*r*(np.expm1(-b)+b)))
                        np.testing.assert_allclose(convex-linear, lookup.loc[(tag, block, h), candidate]-
                            lookup.loc[(tag, block, h), control], atol=1.e-11, rtol=0.)
                        costs.append(dict(branch=tag, block=block, h=h, pair=candidate+'_minus_'+control,
                            linear_gain=linear, convex_cost=convex, ordinary_delta=convex-linear))
                        if candidate == 'V':
                            full_b = np.log(forecasts['V']/comparisons[control])
                            pieces = [profile(w[d, ok[d]], y[d, ok[d]]/comparisons[control][d, ok[d]],
                                y[d, ok[d]]/forecasts['V'][d, ok[d]], full_b[d, ok[d]])
                                for d in range(len(y)) if ok[d].any()]
                            totals = {field: sum(row[field] for row in pieces) for field in ('ordinary', 'profile', 'scale')}
                            np.testing.assert_allclose(totals['ordinary'], convex-linear, atol=1.e-11, rtol=0.)
                            control_profiles.append(dict(branch=tag, block=block, h=h, control=control, **totals))
                    for d in range(len(y)):
                        if not ok[d].any():
                            continue
                        valid = ok[d]
                        vk = np.log(forecasts['V'][d, valid]/forecasts['K'][d, valid])
                        result = profile(w[d, valid], y[d, valid]/forecasts['K'][d, valid],
                            y[d, valid]/forecasts['V'][d, valid], vk)
                        all_eligible = bool(eligible[d, valid].all())
                        any_cap = bool((abs(a['uncapped'][2:4, d][:, valid]) > .5).any())
                        if all_eligible and not any_cap:
                            assert abs(result['profile']) <= 1.e-11
                        clamp_rows.append(dict(branch=tag, block=block, h=h, date=str(a['query_s'][d]),
                            all_assessed_eligible=int(all_eligible), any_pair_cap=int(any_cap), **result))
                    common = a['train_common']
                    coverage.append(dict(branch=tag, block=block, h=h, m=int(a['m']), D=int(a['D']),
                        data_weight=float(a['weights'].sum()), donor_vintages=len(np.unique(a['train_source_vintage'][common])),
                        query_vintages=len(np.unique(a['query_source_vintage'])),
                        median_age=float(np.median(a['query_source_observation_age'])),
                        common_only=int(a['common_only'].sum()), fallback=int(a['fallback'].sum())))
                    relevant = days[(days.branch == tag) & (days.block == block) & (days.h == h)]
                    for vintage in np.unique(a['query_source_vintage']):
                        take = a['query_source_vintage'] == vintage
                        date_set = set(a['query_s'][take].astype(str))
                        for control, group in relevant.groupby('control'):
                            selected = group[group.date.isin(date_set)]
                            assert len(selected) == int(take.sum())
                            states.append(dict(branch=tag, block=block, h=h, control=control, vintage=str(vintage),
                                issued_origins=int(take.sum()), assessed_origins=int(ok[take].any(1).sum()),
                                positive_rows=int(ok[take].sum()), gain=float(selected.gain.sum())))
    for row in extremes:
        key = (row['branch'], row['block'], row['h'], row['date'])
        row['source_vintage'] = source_by_issue[key]
        targets = targets_by_issue[key]
        known = targets[~np.isnat(targets)]
        if len(known):
            unique, counts = np.unique(known, return_counts=True)
            best = int(counts.argmax())
            row.update(target_mode=str(unique[best]), target_mode_names=int(counts[best]),
                target_unique_dates=len(unique), target_known_names=len(known))
        else:
            row.update(target_mode='', target_mode_names=0, target_unique_dates=0, target_known_names=0)
    tables = {'summary': summary.reset_index(), 'concentration': pd.DataFrame(concentration),
        'daily_extremes': pd.DataFrame(extremes),
        'profile_totals': pd.DataFrame(profiles), 'direction_cost': pd.DataFrame(costs),
        'control_profiles': pd.DataFrame(control_profiles),
        'component_gain': pd.DataFrame(component_rows), 'borrowed_gain': pd.DataFrame(borrowed),
        'query_identity': pd.DataFrame(identities), 'clamp_profiles': pd.DataFrame(clamp_rows),
        'source_coverage': pd.DataFrame(coverage), 'source_state': pd.DataFrame(states)}
    text = '# Круг 838 R1: фиксированный shared/private разбор\n\n'
    text += f"Ранний допуск {int(decisions.passed.sum())}/6; конечные цели Г-006 этим не доказаны.\n\n"
    for name in ('L_J', 'V837', 'N', 'A', 'K'):
        text += f"V лучше {name}: {int((annual.V+1.e-12 < annual[name]).sum())}/6 годовых срезов.\n\n"
    text += '''## Что изменилось и что осталось причиной неудачи

R1 улучшил V837 на всех h 2018: на 0.003241 / 0.005744 / 0.011558
QLIKE. Но L_J остался лучше V на 0.004530 / 0.004447 / 0.003702.
В 2016 V лучше L_J, однако хуже V837 и source-free N/A на всех h.
Ни одного внешнего сочетания не хватило для одновременного выигрыша
против всего списка контролей; полный допуск 0/6.

На известных исходах 2018 shared linear gain отрицателен на каждом h.
Private gain отрицателен на h1/h5, положителен на h22. У всей V−L_J
linear gain также отрицателен: derivative в нуле фиксированного луча
L_J*exp(alpha log(V/L_J)) положительна. Выпуклость исключает улучшение
известной QLIKE 2018 любым alpha>0 на этом именно луче. Новых прогнозов
или конечной оценки выбранного alpha здесь нет. Это не основание
менять знак или амплитуду модели по 2018 и не предел всех NFCI функций.

В 2016 ordinary выигрыш целиком поддержан масштабом: профиль V/L_J
ухудшен на всех h. В 2018 на h1/h5 ухудшены оба вклада; на h22 профиль
немного улучшен (−0.000027), но масштаб ухудшен (+0.003728).
Ссылка только на личные пропорции не объяснила бы эту ошибку.

Текущий q полезнее fixed-query K в пяти из шести годовых сочетаний.
Все три V−K и все три V−A выигрыша 2018 исчезают после удаления пяти лучших дат;
они не являются устойчивым повседневным эффектом. На h1 весь выигрыш
R1 против V837 фактически равен одному лучшему дню; на h22 выигрыш
против V837 остаётся положительным без пяти лучших (+0.003611).

Лучшие origin против V837 в 2018: 06.04 на h1, 02.04 на h5 и 07.03
на h22. Исходный raw personal calendar связывает все три с ОДНОЙ
целевой датой 09.04.2018 у всех 17 имён. Это один общий эпизод,
не три независимых подтверждения. daily_extremes сохраняет origin,
source vintage и actual target dates; будущий target не был входом.

Предсказанная shared-природа V/K подтверждена: в 2018 разница профиля
численно нулевая, весь current-q вклад — масштаб. Два clipped запроса
на h22 2016 создают небольшой profile эффект; это механизм cap,
не обнаруженные личные source slopes. Полный component cost остаётся
у целой выдачи: знак линейной части не является counterfactual loss.

Common-only IRAO в 2015Q2 получил положительные M17 вклады против L_J:
0.002003 / 0.002735 / 0.004453. Его прошлые r не участвовали в fit,
current запросы не удалялись. Это один ранний квартал, повторённый
в обеих одинаковых ветвях, а не два независимых подтверждения. Он не
заменяет требование широты private-active имён и не закрывает 0/6.

'''
    text += '''Все прогнозы неизменны после зарегистрированного fit. Нет нового
шага, alpha, модели без компонента или выбранного по y источника.
Shared/private линейные gains суммируются; convex cost относится к
целому выданному направлению и не распределяется по частям произвольно.
Cap correction = log(F/L_J)−shared_raw−private_raw, fallback части равны0.
Ordinary delta точно cost−Gshared−Gprivate−Gcap. Никакой component-only
forecast для оценки качества не строился.

V/K uncapped delta=gamma_q(q−q0) одинаков для eligible имён origin.
Без cap/fallback профиль V−K равен0; изменения профиля из-за masks/cap
не объявляются личной source информацией. V/A включает refit private
и общих коэффициентов. K не является causal placebo.

Borrowed gains используют исходные M17 веса всех17, не перенормируют
common-only группу. Принадлежность получателя известна утром; assessed
targets служат только этому постфактум описанию, не прогнозной маске.
Неподдержанные прошлые имена не давали Y в общий fit; n_i=0 не заполнялся1.

Source clock — принятый ALFRED civil-day/D+2, не измеренный ingestion.
52 weekly состояния не умножаются на17; источник не равен stock RV.
Final full остаётся HYBRID_COMPATIBILITY_PENDING даже при dev6/6.
H152_P22 не менялась, full/test2019/OOS/R22/DM не открывались.

'''
    for name in ('summary', 'direction_cost', 'component_gain', 'profile_totals', 'source_coverage'):
        text += '\n## '+name+'\n\n```text\n'+tables[name].to_string(index=False)+'\n```\n'
    payload = {name+'.csv': frame.to_csv(index=False).encode() for name, frame in tables.items()}
    payload['ANALIZ.md'] = text.encode()
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: fixed profile/cost/component/borrowed/source identities; no new forecast')


if __name__ == '__main__':
    run('--check' in sys.argv)
