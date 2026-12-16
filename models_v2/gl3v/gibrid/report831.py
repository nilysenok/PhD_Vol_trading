"""Describe K834 frozen quality, preserving all negative comparisons."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .screen591 import ROOT

OUT = ROOT / 'deep_831'


def run(check):
    ledger = pd.read_csv(OUT / 'ledger.csv', dtype={'block': str})
    days = pd.read_csv(OUT / 'days.csv', dtype={'block': str})
    decision = pd.read_csv(OUT / 'decision.csv')
    annual = ledger[~ledger.block.str.contains('Q')]
    pivot = annual.pivot(index=['branch', 'block', 'h'], columns='rule', values='loss')
    summary = pivot[['F', 'L_J', 'C', 'S', 'M']].copy()
    for name in ('L_J', 'C', 'S', 'M'):
        summary['F_minus_' + name] = pivot.F - pivot[name]
    concentration = []
    for (tag, block, h, control), frame in days.groupby(['branch', 'block', 'h', 'control']):
        gain = frame.gain.to_numpy()
        total = gain.sum()
        expected = float(pivot.loc[(tag, block, h), control] - pivot.loc[(tag, block, h), 'F'])
        np.testing.assert_allclose(total, expected, rtol=0., atol=1.e-12)
        ranked = np.sort(gain)[::-1]
        concentration.append(dict(branch=tag, block=block, h=h, control=control, gain=total,
                                  positive_days=int((gain > 0).sum()), days=len(gain),
                                  top_day_gain=float(ranked[0]), without_best_day=float(total - ranked[0]),
                                  without_best_five=float(total - ranked[:5].sum())))
    text = '# Круг831: полный путь условного среднего\n\n'
    text += 'Принятая модель H152_P22 не изменена. Это ранний исследовательский опыт.\n'
    text += 'Положительная F_minus означает ухудшение. Цели Г-006 не объявляются достигнутыми.\n\n'
    text += '```text\n' + summary.to_string(float_format=lambda x: f'{x:.9f}') + '\n```\n\n'
    text += 'Допуск: ' + str(int(decision.passed.sum())) + '/6.\n\n'
    text += '```text\n' + decision.to_string(index=False) + '\n```\n\n'
    text += ('Поддержка6/6 проверена до внешних потерь. СравнениеF/C проверяет\n'
             'полный путь сверх проекции17/4/1 и общейKGE; F/S — порядок\n'
             'сверх внутриблочного распределения; F/M — добавку сверх двух\n'
             'совпавших моментов весов(ESS и массы). Это не доказательство\n'
             'одинаковой сложности всех функций и не новый источник данных.\n'
             'Две исторические IRAOпары без допустимого пути исключены из\n'
             'библиотеки одинаково у четырёх правил до потерь(831A); оценочные\n'
             'запросы сохранены с общим fallbackL_J. Порог допуска не менялся.\n\n'
             'concentration.csv сохраняет дневной вклад и результат без одной/пяти\n'
             'лучших дат для всех девяти контролей. Это диагностика, не изменение\n'
             'состава оценки. Новых full/2019, R22 и DM нет.\n')
    action = []
    for tag, block in [('full', '2016'), ('T2019', '2018')]:
        for h in (1, 5, 22):
            with np.load(ROOT / 'early_831' / f'{tag}_{block}_{h}.npz') as a:
                shifts = np.log(a['forecasts'] / a['query_LJ'])
                for z, rule in enumerate('CFSM'):
                    action.append(dict(branch=tag, block=block, h=h, rule=rule,
                        queries=a['query_LJ'].size, supported=int(a['stats'][:, :, 7].sum()),
                        at_cap=int((abs(shifts[z]) > .5 - 1.e-12).sum()),
                        up=int((shifts[z] > 1.e-12).sum()), down=int((shifts[z] < -1.e-12).sum()),
                        median_ESS=float(np.median(a['stats'][:, :, z])),
                        reference_F_median_mass=float(np.median(a['stats'][:, :, 5])),
                        reference_M_median_temperature=float(np.median(a['stats'][:, :, 4]))))
    action = pd.DataFrame(action)
    conc = pd.DataFrame(concentration)
    text += '\n## Источник частичного выигрыша\n\n'
    text += ('F лучше сжатогоC на ' + str(int((summary.F_minus_C < 0).sum())) +
             '/6 годовых срезах, но хуже L_J на ' + str(int((summary.F_minus_L_J > 0).sum())) +
             '/6. Улучшение слабого условного среднего не подтверждает улучшение гибрида.\n')
    text += ('Упорядоченный путьF лучше сортированногоS только на ' +
             str(int((summary.F_minus_S < 0).sum())) + '/6. После удаления пяти лучших\n'
             'дат вклад противS положителен на ' +
             str(int((conc[conc.control == 'S'].without_best_five > 0).sum())) +
             '/6; устойчивого доказательства пользы порядка нет.\n')
    text += ('КонтрольM уравнивает ESS и массу: F лучше него на ' +
             str(int((summary.F_minus_M < 0).sum())) + '/6, после удаления пяти лучших\n'
             'дат положительный вклад остаётся на ' +
             str(int((conc[conc.control == 'M'].without_best_five > 0).sum())) +
             '/6. На2016h1 знак сравненияC/F меняется при контроле массы/ESS;\n'
             'поэтому шесть побед надC нельзя приписать только новой информации.\n\n')
    text += '```text\n' + action[action.rule == 'F'].to_string(index=False) + '\n```\n\n'
    text += ('Все4284запроса2016 поддержаны; в2018 поддержаны4302из4318,\n'
             'оставшиеся16 у всех вариантов сохранилиL_J. Это не сокращение\n'
             'оцениваемой панели. МедианыESS/массы/температуры приведены по\n'
             'полной панели запросов; неподдержанные значения не выкидывались.\n'
             'Частоты достижения cap различаются поh при одинаковой геометрии;\n'
             'это ограничение действия, а не новый информационный сигнал.\n\n'
             'Следующий научный вопрос — калибровка нелинейного условного среднего\n'
             'относительно сильногоL_J и устойчивость добавки в отдельных эпохах.\n'
             'Плохой перенос не доказывает отсутствия информации в траектории.\n'
             'Новый опыт требует новой карточки: менять параметры831 по этим\n'
             'потерям запрещено. Основная H152_P22 сохраняется.\n')
    payload = {'action.csv': action.to_csv(index=False).encode(), 'summary.csv': summary.reset_index().to_csv(index=False).encode(),
               'concentration.csv': pd.DataFrame(concentration).to_csv(index=False).encode(),
               'ANALIZ.md': text.encode()}
    for name, value in payload.items():
        path = OUT / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print('PASS: all 54 daily-sum identities; admission', int(decision.passed.sum()), '/6')


if __name__ == '__main__':
    run('--check' in sys.argv)
