"""Post-release fixed-forecast attribution of K840; never produces a new forecast."""
import sys
import numpy as np
import pandas as pd
from .input837 import ROOT
from .diagnostic833 import profile

OUT = ROOT / 'deep_837'
RULES = ('N', 'A', 'V', 'M', 'K')


def run(check=False):
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    decisions = pd.read_csv(OUT / 'decision.csv')
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    assert len(ledger) == 702 and len(decisions) == 6, 'quality release required before attribution'
    annual = ledger[~ledger.block.str.contains('Q')]
    pivot = annual.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    summary = pivot[['V', 'L_J', 'F835', 'N', 'A', 'M', 'K']].copy()
    for rule in ('L_J', 'F835', 'N', 'A', 'M', 'K'):
        summary['V_minus_' + rule] = pivot.V - pivot[rule]
    concentration = []
    for (tag, block, h, control), frame in days.groupby(['branch', 'block', 'h', 'control']):
        gain = frame.gain.to_numpy()
        total, top = float(gain.sum()), np.sort(gain)[::-1]
        np.testing.assert_allclose(total, pivot.loc[(tag, block, h), control] -
            pivot.loc[(tag, block, h), 'V'], atol=1.e-12, rtol=0.)
        concentration.append(dict(branch=tag, block=block, h=h, control=control, gain=total,
            days=len(gain), positive_days=int((gain > 0).sum()), top_day_gain=float(top[0]),
            without_best_day=float(total-top[0]), without_best_five=float(total-top[:5].sum())))
    coverage, actions, profiles, increments, episodes = [], [], [], [], []
    for tag, block in (('full', '2016'), ('T2019', '2018')):
        for h in (1, 5, 22):
            with np.load(ROOT / 'early_837' / f'{tag}_{block}_{h}.npz') as a, np.load(
                    ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
                np.testing.assert_array_equal(a['query_s'], old['s'])
                np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
                y, parent = old['y'], old['L_J']
                ok = y > 0
                w = np.broadcast_to(1. / (17*ok.sum(0)), y.shape)
                predictions = dict(zip(RULES, a['forecasts']))
                ready = a['stats'][:, :, 10] == 1
                source_known = a['query_source_known']
                common = a['train_common']
                coverage.append(dict(branch=tag, block=block, h=h,
                    native_rows=len(a['train_s']), donor_rows=int(common.sum()),
                    donor_origins=len(np.unique(a['train_s'][common])),
                    donor_vintages=len(np.unique(a['train_source_vintage'][common])),
                    donor_q_states=len(np.unique(a['train_q'][common], axis=0)),
                    query_origins=len(a['query_s']), source_known=int(source_known.sum()),
                    query_vintages=len(np.unique(a['query_source_vintage'][source_known])),
                    query_q_states=len(np.unique(a['query_q'][source_known], axis=0)),
                    median_observation_age=float(np.median(a['query_source_observation_age'][source_known])),
                    max_observation_age=int(a['query_source_observation_age'][source_known].max()),
                    median_vintage_age=float(np.median(a['query_source_vintage_age'][source_known])),
                    actual_ready=int(ready.sum()), query_name_rows=parent.size))
                for k, rule in enumerate(RULES):
                    forecast = predictions[rule]
                    shift = np.log(forecast / parent)
                    pieces = [profile(w[d, ok[d]], y[d, ok[d]]/parent[d, ok[d]],
                        y[d, ok[d]]/forecast[d, ok[d]], shift[d, ok[d]])
                        for d in range(len(y)) if ok[d].any()]
                    total = {field: sum(row[field] for row in pieces)
                             for field in ('ordinary', 'profile', 'scale')}
                    np.testing.assert_allclose(total['ordinary'], pivot.loc[(tag, block, h), rule] -
                        pivot.loc[(tag, block, h), 'L_J'], atol=1.e-11, rtol=0.)
                    profiles.append(dict(branch=tag, block=block, h=h, rule=rule, grouping='s', **total))
                    actions.append(dict(branch=tag, block=block, h=h, rule=rule,
                        active_names=int((ready.sum(0) >= 22).sum()), actual_ready=int(ready.sum()),
                        median_ESS=float(np.median(a['stats'][:, :, k][ready])),
                        median_mass=float(np.median(a['mass'][k][ready])),
                        at_cap=int(a['capped'][k].sum()), up=int((shift > 1.e-12).sum()),
                        down=int((shift < -1.e-12).sum())))
                comparisons = dict(predictions, L_J=parent)
                for candidate, control in (('A', 'N'), ('V', 'A'), ('V', 'M'), ('V', 'K'),
                                            ('N', 'L_J'), ('V', 'L_J')):
                    b = np.log(comparisons[candidate][ok] / comparisons[control][ok])
                    rho = y[ok] / comparisons[control][ok]
                    gain = float(np.sum(w[ok]*(rho-1)*b))
                    cost = float(np.sum(w[ok]*rho*(np.expm1(-b)+b)))
                    np.testing.assert_allclose(cost-gain, pivot.loc[(tag, block, h), candidate] -
                        pivot.loc[(tag, block, h), control], atol=1.e-11, rtol=0.)
                    assert cost >= -1.e-13
                    increments.append(dict(branch=tag, block=block, h=h, pair=candidate+'_minus_'+control,
                        linear_gain=gain, convex_cost=cost, ordinary_delta=cost-gain))
                relevant = days[(days.branch == tag) & (days.block == block) & (days.h == h)]
                for vintage in np.unique(a['query_source_vintage']):
                    take = a['query_source_vintage'] == vintage
                    date_set = set(a['query_s'][take].astype(str))
                    for control, group in relevant.groupby('control'):
                        selected = group[group.date.isin(date_set)]
                        assert len(selected) == int(take.sum())
                        episodes.append(dict(branch=tag, block=block, h=h, control=control,
                            vintage=str(vintage), issued_origins=int(take.sum()),
                            assessed_origins=int(ok[take].any(1).sum()), positive_rows=int(ok[take].sum()),
                            gain=float(selected.gain.sum())))
    tables = {'summary': summary.reset_index(), 'concentration': pd.DataFrame(concentration),
        'source_coverage': pd.DataFrame(coverage), 'native_action': pd.DataFrame(actions),
        'profile_totals': pd.DataFrame(profiles), 'direction_cost': pd.DataFrame(increments),
        'source_state': pd.DataFrame(episodes)}
    text = '# Круг 837: прямое native ядро weekly финансовых условий\n\n'
    text += f"Полный ранний допуск: {int(decisions.passed.sum())}/6. "
    text += 'Это development 2016/2018, не достижение конечных целей Г-006.\n\n'
    for rule in ('L_J', 'F835', 'N', 'A', 'M', 'K'):
        wins = int((pivot.V + 1.e-12 < pivot[rule]).sum())
        text += f'V лучше {rule}: {wins}/6 годовых срезов.\n\n'
    text += '''## Что ограничивает результат

В 2018 текущий weekly source улучшил A, N и fixed-query K на всех
трёх h. На h1/h5 он также лучше mass/ESS-matched M. На h22 M сильнее
V на 0.000707; преимущество V над mass/ESS контролем здесь не
подтверждено. M не уравнивает состав доноров. В 2016 current-query
V хуже K на всех h, а на h22 хуже
также N/A/M. Добавочный current-source эффект не переносится одинаково.

Несмотря на отдельные улучшения контролей, в 2018 V хуже L_J на всех
h: +0.007771 / +0.010190 / +0.015260 QLIKE. Для V−L_J и N−L_J
линейный gain отрицателен на всех трёх h 2018; выпуклая цена положительна.
Неудача на этих известных исходах не объясняется только большим шагом:
само направление фиксированной native поправки неверно. Это ограничение
выданных направлений, не доказательство бесполезности любого NFCI закона.

Точнее, для фиксированного луча L_J*exp(α log(V/L_J)) при α=0
производная ordinary QLIKE равна −gain>0 на каждом h 2018.
Кривизна Σw(Y/L_J)b²exp(−αb)>=0. Поэтому никакой α>0 на этом
именно фиксированном луче не улучшит известную QLIKE 2018.
Новых прогнозов, конечных QLIKE для выбранного α и подбора α не было:
это аналитическое следствие fixed-direction gain и выпуклости.

На h1 2018 V уменьшал L_J на всех 4318 выдачах. Cap не сработал
ни у одной головы ни в одном внешнем сочетании, поэтому предел ±0.5
не объясняет результат. В 2018 ухудшены и профиль, и общий масштаб;
последний составляет большую часть потерь. В 2016 оба вклада полезны.
Против A часть маленького source выигрыша чувствительна к лучшим
датам: на h1 2018 удаление пяти лучших меняет знак, на h5/h22 — нет.

В source-state таблице одна Friday остаётся одним информационным
состоянием; reported source q не считается независимым на каждом имени.
В native_action active_names означает >=22 actual-ready запросов,
а не полный support-тест VA/VM/VK. Его точная широта остаётся в
подписанных early_837/personal.csv и support.csv.

'''
    text += '''Все головы используют один native Y_h/L_J_h и один prior22;
нет Y/B warmup, fitted wrapper или private source slopes. V/A меняет
состав, ESS и массу; M уравнивает лишь последние две величины.
K сохраняет donor q, фиксирует query q0 и не является causal placebo.
N использует source-free расстояние условно на общем source-known mask.
Успех только против одного контроля не означает зарегистрированного допуска.

Source vintage — реальная историческая Friday-редакция с известностью
по принятому ALFRED civil-day/D+2 контракту, а не измеренный ingestion.
Отрицательные и нулевые индексы допустимы. Состояние двух индексов
в одной неделе не считается двумя независимыми обновлениями; повторение
на 17 именах также не создаёт новых выпусков. Age и gaps показаны явно.

Для фиксированных G/F: b=log(G/F), rho=Y/F, gain=Σw(rho−1)b,
cost=Σw rho[expm1(−b)+b]>=0; QLIKE(G)−QLIKE(F)=cost−gain.
Это диагностика известных исходов, без нового прогноза/шага по y.
Profile/scale группируются по origin при исходных M17 весах.
Без лучших дат — только концентрационная диагностика, не новая оценка.

'''
    for name in ('summary', 'source_coverage', 'direction_cost', 'profile_totals', 'native_action'):
        text += '\n## '+name+'\n\n```text\n'+tables[name].to_string(index=False)+'\n```\n'
    text += '''
Текущие строки сохранены, cold/unknown/infeasible M дали всем L_J.
Ни ширина, ни q0, ни знак/шаг после результатов не подбирались.
H152_P22 не меняется автоматически; full, тест2019, OOS, R22 и DM
не открывались этим опытом. Собственная production цепочка L_J и
финальная source coverage требуют отдельной квалификации/фиксации.
'''
    payload = {name+'.csv': frame.to_csv(index=False).encode() for name, frame in tables.items()}
    payload['ANALIZ.md'] = text.encode()
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: 66 daily-sum, 30 profile, 36 direction/cost identities; fixed predictions only')


if __name__ == '__main__':
    run('--check' in sys.argv)
