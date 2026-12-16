"""Frozen K838 scientific account, including lineage, concentration and scale."""
import sys
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .diagnostic833 import profile

OUT = ROOT / 'deep_835'


def run(check):
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    decision = pd.read_csv(OUT / 'decision.csv')
    annual = ledger[~ledger.block.str.contains('Q')]
    pivot = annual.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    summary = pivot[['F', 'L_J', 'C', 'S', 'M']].copy()
    for name in ('L_J', 'C', 'S', 'M'):
        summary['F_minus_' + name] = pivot.F - pivot[name]
    prior = pd.read_csv(ROOT / 'deep_831/summary.csv', dtype={'block': str}).set_index(['branch', 'block', 'h'])
    summary['old_F_831'] = prior.F
    summary['F_minus_old_F_831'] = summary.F - prior.F
    concentration = []
    for (tag, block, h, control), frame in days.groupby(['branch', 'block', 'h', 'control']):
        gain = frame.gain.to_numpy()
        total = gain.sum()
        expected = float(pivot.loc[(tag, block, h), control] - pivot.loc[(tag, block, h), 'F'])
        np.testing.assert_allclose(total, expected, rtol=0., atol=1.e-12)
        ranked = np.sort(gain)[::-1]
        concentration.append(dict(branch=tag, block=block, h=h, control=control, gain=total,
            positive_days=int((gain > 0).sum()), days=len(gain), top_day_gain=float(ranked[0]),
            without_best_day=float(total - ranked[0]), without_best_five=float(total - ranked[:5].sum())))
    profiles, action = [], []
    for tag, block in [('full', '2016'), ('T2019', '2018')]:
        for h in (1, 5, 22):
            with np.load(ROOT / 'early_835' / f'{tag}_{block}_{h}.npz') as a, np.load(
                    ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
                np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
                y = old['y']
                ok = y > 0
                weights = np.broadcast_to(1. / (17 * ok.sum(0)), y.shape)
                shift = np.log(a['forecasts'] / old['L_J'])
                for z, rule in enumerate('CFSM'):
                    f = a['forecasts'][z]
                    local = []
                    for d in range(len(old['s'])):
                        use = ok[d]
                        if not use.any():
                            continue
                        row = profile(weights[d, use], y[d, use] / old['L_J'][d, use],
                                      y[d, use] / f[d, use], shift[z, d, use])
                        local.append(row)
                    totals = {name: sum(row[name] for row in local) for name in ('ordinary', 'profile', 'scale')}
                    np.testing.assert_allclose(totals['ordinary'], pivot.loc[(tag, block, h), rule] -
                                               pivot.loc[(tag, block, h), 'L_J'], rtol=0., atol=1.e-11)
                    profiles.append(dict(branch=tag, block=block, h=h, rule=rule, grouping='s', **totals))
                    action.append(dict(branch=tag, block=block, h=h, rule=rule,
                        queries=old['L_J'].size, supported=int(a['stats'][:, :, 7].sum()),
                        at_cap=int((abs(shift[z]) > .5 - 1.e-12).sum()),
                        up=int((shift[z] > 1.e-12).sum()), down=int((shift[z] < -1.e-12).sum()),
                        median_ESS=float(np.median(a['stats'][:, :, z])),
                        reference_F_median_mass=float(np.median(a['stats'][:, :, 5])),
                        observed_mean_rho=float(np.sum(weights[ok] * (y[ok] / old['L_J'][ok]))),
                        mean_mu=float(np.sum(weights[ok] * (f[ok] / old['L_J'][ok])))))
    concentration = pd.DataFrame(concentration)
    profiles, action = pd.DataFrame(profiles), pd.DataFrame(action)
    text = '''# Круг 835: условное среднее на собственной опоре

Геометрия полного и сжатого пути, KGE, Gaussian-веса, matched ESS,
псевдомасса 22 и предел действия сохранены из 831. Изменён обучающий
ответ: теперь Y/L_J соответствующего горизонта, а не Y/B. Новая выдача
равна L_J * μ с прежним ограничением логарифма. Это изменение задачи
калибровки, не новый источник данных и не готовый перенос F/C.

В таблице положительный F_minus означает ухудшение.

```text
'''
    text += summary.to_string(float_format=lambda v: f'{v:.9f}') + '\n```\n\n'
    text += 'Полный допуск: ' + str(int(decision.passed.sum())) + '/6.\n\n'
    text += '```text\n' + decision.to_string(index=False) + '\n```\n\n'
    text += ('F лучше L_J на ' + str(int((summary.F_minus_L_J < 0).sum())) +
             '/6 годовых срезах; лучше сжатого C на ' + str(int((summary.F_minus_C < 0).sum())) +
             '/6; лучше сортированного S на ' + str(int((summary.F_minus_S < 0).sum())) +
             '/6; лучше контроля ESS и массы M на ' + str(int((summary.F_minus_M < 0).sum())) + '/6.\n')
    text += ('По сравнению с прежним F из 831, качество улучшилось на ' +
             str(int((summary.F_minus_old_F_831 < 0).sum())) +
             '/6 срезах. Это отдельное сравнение условных задач; оно не заменяет\n'
             'исходный допуск и не доказывает полезность полного порядка.\n\n')
    chosen = concentration[concentration.control == 'L_J']
    text += ('После удаления пяти лучших дат положительный выигрыш относительно\n'
             'L_J остаётся на ' + str(int((chosen.without_best_five > 0).sum())) +
             '/6 срезах. Все исходные дни остаются в основной оценке;\n'
             'удаление используется только как диагностика концентрации.\n\n')
    text += '## Профиль и масштаб фиксированных выдач\n\n'
    text += ('Положительное число означает ухудшение относительно L_J.\n'
             'Это разложение со знанием исходов по утрам выдачи s.\n\n```text\n')
    text += profiles.to_string(index=False, float_format=lambda v: f'{v:.9f}') + '\n```\n\n'
    text += '## Поддержка и действие\n\n```text\n'
    text += action[action.rule == 'F'].to_string(index=False) + '\n```\n\n'
    text += '''Здесь observed_mean_rho — фактическое среднее Y/L_J, а mean_mu —
средняя выданная поправка F/L_J на той же M17-маске; первое недоступно
утром выдачи. В 2016 году наблюдённое отношение ниже единицы и снижение
прогноза помогает. В 2018 году наблюдённое отношение выше единицы,
но алгоритм всё равно преимущественно снижает уровень. Отсутствие
срабатываний cap исключает насыщение как объяснение смены знака в
этом опыте. И профиль, и масштаб относительно L_J меняют знак между
этими годами. Это конкретное ограничение переносимости калибровки,
а не доказательство отсутствия информации в полном пути.

Все текущие запросы сохранены, неподдержанные получили L_J.
Горизонтные источники проверены по S01 и исходным Q-экспортам 828;
геометрические stats до чтения текущих y совпали с 831. Здесь нет
выбора bandwidth, шага, знака, имён или периода после просмотра потерь.
Основная H152_P22 не меняется без отдельного полного допуска и проверки
переноса. Исходная цель Г-006 этим исследовательским отчётом не закрыта.
'''
    payload = {'summary.csv': summary.reset_index().to_csv(index=False).encode(),
               'concentration.csv': concentration.to_csv(index=False).encode(),
               'profile_totals.csv': profiles.to_csv(index=False).encode(),
               'action.csv': action.to_csv(index=False).encode(), 'ANALIZ.md': text.encode()}
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: 54 daily-sum identities, 24 fixed profile/scale identities; admission', int(decision.passed.sum()), '/6')


if __name__ == '__main__':
    run('--check' in sys.argv)
