"""Frozen K839 account: benchmark attribution, sparse updates and fixed loss decomposition."""
import sys
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .diagnostic833 import profile

OUT = ROOT / 'deep_836'


def run(check):
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    decision = pd.read_csv(OUT / 'decision.csv')
    annual = ledger[~ledger.block.str.contains('Q')]
    pivot = annual.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    summary = pivot[['V', 'L_J', 'F835', 'N', 'A', 'M', 'Q', 'K']].copy()
    for name in ('L_J', 'F835', 'N', 'A', 'M', 'Q', 'K'):
        summary['V_minus_' + name] = pivot.V - pivot[name]
    concentration = []
    for (tag, block, h, control), frame in days.groupby(['branch', 'block', 'h', 'control']):
        gain = frame.gain.to_numpy()
        total = gain.sum()
        np.testing.assert_allclose(total, pivot.loc[(tag, block, h), control] -
                                   pivot.loc[(tag, block, h), 'V'], atol=1.e-12, rtol=0.)
        top = np.sort(gain)[::-1]
        concentration.append(dict(branch=tag, block=block, h=h, control=control, gain=total,
            positive_days=int((gain > 0).sum()), days=len(gain), top_day_gain=float(top[0]),
            without_best_day=float(total - top[0]), without_best_five=float(total - top[:5].sum())))
    source_rows, action, profiles, states, increments = [], [], [], [], []
    bank_info = pd.read_csv(ROOT / 'early_836/banks.csv', dtype={'block': str}).set_index(['branch', 'block'])
    for tag, block in [('full', '2016'), ('T2019', '2018')]:
        with np.load(ROOT / 'early_836' / f'query_{tag}_{block}.npz') as query, np.load(
                ROOT / 'early_836' / f'nuisance_{tag}_{block}.npz') as nuisance:
            bank = bank_info.loc[(tag, block)]
            source_rows.append(dict(branch=tag, block=block, bank_origins=int(bank.rows),
                bank_captures=int(bank.captures), bank_levels=int(bank.levels),
                query_captures=len(np.unique(query['source_capture_utc'])),
                query_levels=len(np.unique(query['source_level'])),
                median_age=float(np.median(query['source_row_age_days'])),
                max_age=float(np.max(query['source_row_age_days'])),
                known_H=int(nuisance['stats'][:, :, 12].sum()), query_name_rows=query['B'].size,
                median_ESS_V=float(np.median(nuisance['stats'][:, :, 2])),
                median_mass_V=float(np.median(nuisance['stats'][:, :, 7]))))
            captures = query['source_capture_utc'].copy()
            for h in (1, 5, 22):
                with np.load(ROOT / 'early_836' / f'{tag}_{block}_{h}.npz') as a, np.load(
                        ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
                    y, parent = old['y'], old['L_J']
                    ok = y > 0
                    w = np.broadcast_to(1. / (17 * ok.sum(0)), y.shape)
                    predictions = dict(zip(('N', 'A', 'V', 'M', 'Q', 'K'), a['forecasts']))
                    for rule, forecast in predictions.items():
                        shift = np.log(forecast / parent)
                        pieces = []
                        for d in range(len(old['s'])):
                            valid = ok[d]
                            if not valid.any():
                                continue
                            pieces.append(profile(w[d, valid], y[d, valid] / parent[d, valid],
                                                  y[d, valid] / forecast[d, valid], shift[d, valid]))
                        totals = {field: sum(row[field] for row in pieces)
                                  for field in ('ordinary', 'profile', 'scale')}
                        np.testing.assert_allclose(totals['ordinary'], pivot.loc[(tag, block, h), rule] -
                                                   pivot.loc[(tag, block, h), 'L_J'], atol=1.e-11, rtol=0.)
                        profiles.append(dict(branch=tag, block=block, h=h, rule=rule, grouping='s', **totals))
                        k = ('N', 'A', 'V', 'M', 'Q', 'K').index(rule)
                        action.append(dict(branch=tag, block=block, h=h, rule=rule,
                            fitted_names=int(a['fitted'][k].sum()), query_name_rows=parent.size,
                            issued_known=int(a['query_common_known'].sum()),
                            at_cap=int((abs(shift) > .5 - 1.e-12).sum()),
                            up=int((shift > 1.e-12).sum()), down=int((shift < -1.e-12).sum())))
                    for candidate_name, control_name in (('A', 'N'), ('V', 'A'), ('V', 'K'), ('V', 'M')):
                        b = np.log(predictions[candidate_name][ok] / predictions[control_name][ok])
                        ratio = y[ok] / predictions[control_name][ok]
                        linear_gain = float(np.sum(w[ok] * (ratio - 1.) * b))
                        convex_cost = float(np.sum(w[ok] * ratio * (np.expm1(-b) + b)))
                        delta = convex_cost - linear_gain
                        np.testing.assert_allclose(delta, pivot.loc[(tag, block, h), candidate_name] -
                                                   pivot.loc[(tag, block, h), control_name], atol=1.e-11, rtol=0.)
                        assert convex_cost >= -1.e-13
                        increments.append(dict(branch=tag, block=block, h=h,
                            pair=candidate_name + '_minus_' + control_name,
                            linear_gain=linear_gain, convex_cost=convex_cost, ordinary_delta=delta))
                    for control in ('L_J', 'A', 'M', 'Q', 'K', 'N'):
                        reference = parent if control == 'L_J' else predictions[control]
                        rv, rr = y[ok] / predictions['V'][ok], y[ok] / reference[ok]
                        gain = np.zeros_like(y)
                        gain[ok] = w[ok] * (rr - np.log(rr) - rv + np.log(rv))
                        for capture in np.unique(captures):
                            take = captures == capture
                            states.append(dict(branch=tag, block=block, h=h, control=control, capture=capture,
                                origins=int(take.sum()), assessed_origins=int(ok[take].any(1).sum()),
                                positive_rows=int(ok[take].sum()), gain=float(gain[take].sum()),
                                first=str(old['s'][take][0]), last=str(old['s'][take][-1]),
                                min_age=float(query['source_row_age_days'][take].min()),
                                max_age=float(query['source_row_age_days'][take].max())))
    profiles, action = pd.DataFrame(profiles), pd.DataFrame(action)
    increments = pd.DataFrame(increments)
    source_rows, states = pd.DataFrame(source_rows), pd.DataFrame(states)
    concentration = pd.DataFrame(concentration)
    text = '''# Круг 836: sparse VVIX и причинный expanding warmup

Новый вход — только последний доказанный VVIX snapshot и его настоящий
возраст. Это не ежедневная история. Первый nuisance этап обучался на Y/B,
второй — только на native Y/L_J соответствующего горизонта. Исторические
H сохранялись из собственных прошлых fit-префиксов; текущим банком они
не пересчитывались. Все параметры и контроли зафиксированы до потерь.

В таблице положительный V_minus означает ухудшение.

```text
'''
    text += summary.to_string(float_format=lambda z: f'{z:.9f}') + '\n```\n\n'
    text += 'Полный допуск: ' + str(int(decision.passed.sum())) + '/6.\n\n```text\n'
    text += decision.to_string(index=False) + '\n```\n\n'
    for name in ('L_J', 'F835', 'N', 'A', 'M', 'Q', 'K'):
        text += ('V лучше ' + name + ' на ' + str(int((summary['V_minus_' + name] < 0).sum())) + '/6 годовых срезах.\n')
    text += '''
N/A являются no-value kernels только условно на общем source-dependent
known/ESS mask. M уравнивает два момента весов, но не все функции или
штрафы после нормировки. Q — прямой ordinary value контроль. K сохраняет
donor dictionary, а query value фиксирует старой median(initial83).
V/K различает актуальный query-value условно на словаре, не все эффекты
источника вообще. V/A может включать refit общих/private коэффициентов;
это не чистый причинный эффект VVIX.

## Реальная поддержка источника

```text
'''
    text += source_rows.to_string(index=False) + '\n```\n\n'
    text += '''Каждый capture остаётся одним информационным обновлением. Повторение
на 17 бумагах и сотнях дат не увеличивает это число. Возраст 200–303 дня
не превращался в свежую котировку; source_state.csv показывает результат
по каждому реально использованному capture, без исключения старых состояний.
query_captures описывает все выданные прогнозы. assessed_origins и
positive_rows отдельно показывают, где к концу периода созрели метки;
последние прогнозы h22 не становятся наблюдениями с известным исходом.
Начальный joint bank имел 83 origin и три уровня; expanding банк пополнялся
только зрелыми прошлыми Y/B с теми же правилами для всех nuisance голов.

## Профиль и масштаб фиксированных выдач

Положительное число означает ухудшение относительно L_J. Разложение
по утрам s использует неизменные M17-веса и известные исходы.

```text
'''
    text += profiles.to_string(index=False, float_format=lambda z: f'{z:.9f}') + '\n```\n\n'
    text += '## Действие финальных ordinary голов\n\n```text\n'
    text += action.to_string(index=False) + '\n```\n\n'
    text += '''## Направление и выпуклая цена фиксированных пар

Для уже выданных G/F положено b=log(G/F), rho=Y/F.
Линейный выигрыш gain=Σw(rho−1)b, выпуклая цена
cost=Σw rho[expm1(−b)+b] неотрицательна. Точное ухудшение
QLIKE(G)−QLIKE(F)=cost−gain. Новых прогнозов и выбранного по y
шага здесь нет. Это диагностика известных исходов.

A хуже N во всех шести сочетаниях. В 2016 направление A−N локально
полезно, но цена полного шага выше выигрыша. В 2018 сам gain
отрицателен на всех h: причина не сводится к слишком большому шагу.
A−N также включает refit общих коэффициентов. Частную причинную долю
calendar и private калибровки это сравнение не идентифицирует.
Переносить весь wrapper на новый источник автоматически нельзя;
отрицательный результат этой процедуры не доказывает бесполезность
VVIX вообще или иного, более свежего weekly канала.

```text
'''
    text += increments.to_string(index=False, float_format=lambda z: f'{z:.9f}') + '\n```\n\n'

    text += '''Все текущие запросы сохранены. Unknown или cold случаи получили L_J;
placeholder H=B/μ=1 никогда не использовался как настоящий H в fit.
STOP_SCHEMA0 сохранён: исправление NaN-представления unknown raw не
изменило known inputs, коэффициенты и прогнозы. Raw ranges/divisors tV/tM
сохранены в signed export: возможное усиление малых различий не скрыто.
concentration.csv содержит результаты без одной/пяти лучших дат как
диагностику, а не изменённый состав основной оценки.

Гипотеза не перенастраивалась по результатам. H152_P22 не меняется без
отдельного допуска и проверки переноса. Новых full / теста 2019 / OOS,
R22 и DM не рассчитывалось; исходные цели Г-006 этим отчётом не закрыты.
'''
    payload = {'direction_cost.csv': increments.to_csv(index=False).encode(), 'summary.csv': summary.reset_index().to_csv(index=False).encode(),
               'concentration.csv': concentration.to_csv(index=False).encode(),
               'profile_totals.csv': profiles.to_csv(index=False).encode(),
               'native_action.csv': action.to_csv(index=False).encode(),
               'source_coverage.csv': source_rows.to_csv(index=False).encode(),
               'source_state.csv': states.to_csv(index=False).encode(), 'ANALIZ.md': text.encode()}
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: 72 daily-sum, 36 profile, 24 direction/cost identities; admission', int(decision.passed.sum()), '/6')


if __name__ == '__main__':
    run('--check' in sys.argv)
