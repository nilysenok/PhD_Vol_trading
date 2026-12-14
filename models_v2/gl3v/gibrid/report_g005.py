"""Сводки Г-005 по уже опубликованным метрикам без выбора победителя."""
import argparse

import pandas as pd

from .planki_g004 import ROOT, summary, GOAL


def table(rows):
    if max(map(len,rows)) > 60:
        raise ValueError('Широкая таблица')
    return '\n```\n'+'\n'.join(rows)+'\n```\n'


def details(n):
    directory = ROOT/f'krug_{n}'
    df = pd.read_csv(directory/'REZ.csv')
    dm = pd.read_csv(directory/'DM_BENCHMARKS.csv')
    ext = pd.read_csv(directory/'ZNACH.csv')
    out = []
    for rule,sub in df.groupby('pravilo',sort=False):
        out.append(f'### {rule}\n')
        rows = ['Срез     h   Цель     Факт      Разница   Взята']
        for period,label,goals in [('full','2017–25',GOAL[:3]), ('T2019','2019',GOAL[3:]),
                                   ('extended','03.02',GOAL[:3])]:
            for h,t in zip((1,5,22),goals):
                v = sub.loc[sub.h.eq(h)&sub.period.eq(period),'m17'].item()
                rows.append(f'{label:7} {h:2}  {t:.3f}  {v:.6f}  {v-t:+.6f}   '+('да' if v<=t else 'нет'))
        out.append(table(rows))
        rows = [' h   p full   Холм 3   Холм 9  без 2022   по 03.02']
        for h in (1,5,22):
            a = dm[dm.pravilo.eq(rule)&dm.h.eq(h)&dm.benchmark.eq('harj')].set_index('period')
            b = a.loc['full']
            e = ext.loc[ext.period.eq('extended')&ext.h.eq(h)&ext.pravilo.eq(rule),'p2'].item()
            rows.append(f'{h:2} {b.p2:8.4g} {b.p2_holm3_harj:8.4g} {b.p2_holm9:8.4g} '
                        f'{a.loc["full_bez2022","p2"]:9.4g} {e:10.4g}')
        out.append(table(rows))
    return '\n'.join(out)


def accounting(first):
    last = first+2
    a = pd.read_csv(ROOT/'POPYTKI.csv')
    b = pd.read_csv(ROOT/'OTKRYTIYA.csv')
    end = b.loc[b.krug.eq(last)].iloc[-1]
    count = a.loc[a.krug.eq(last),'nomer'].max()
    for tag in ('full','T2019'):
        seen = b.period.eq(tag)
        if not (seen.cumsum()==b['nakop_chisla_'+tag]).all():
            raise ValueError(tag)
        if not ((seen&~b.duplicated(['pravilo','period'])).cumsum()==b['nakop_pary_'+tag]).all():
            raise ValueError(tag)
    f,t,x,y = end.iloc[6:]
    return (f'К концу круга {last} учтено {count} попыток. Для full\n'
            f'и теста 2019 открыто {f} и {t} пар, {x} и {y} чисел.\n')


def render(first):
    last = first+2
    intro = (ROOT/f'SVODKA_{first}_{last}.md').read_text().strip()
    gates = pd.DataFrame([r for n in range(first+int(first==501),last+1) for r in summary(n)])
    parts = [f'# Круги {first}–{last}\n',intro,accounting(first)]
    rows = ['Правило        Лучше    Цели   Планки 0 1 2 3']
    for r in gates.itertuples():
        marks = ' '.join('+' if v else '−' for v in (r.level0,r.level1,r.level2,r.level3))
        rows.append(f'{r.rule:14}  {r.beats_best}/6     {r.targets}/6          {marks}')
    parts.append(table(rows))
    parts.append("""«Лучше» показывает число сравнений с лучшей из трёх
закрытых компонент. Планки отмечены по численным условиям
отдельно. Семейства предложены после просмотра истории,
поэтому выбор по full на уровне идей уже состоялся.
Все правила опубликованы. По оценочным результатам
выбор формулы для внедрения не проводился.

03.02 означает продление по 03.02.2026 с ориентирами full.
Разница равна факту минус цель. Двусторонний DM–NW
сравнивает с HAR-J К14. Поправки Холма для full относятся
к трём горизонтам и девяти парам с закрытыми моделями.
В последних столбцах исходные p без 2022 и для продления.
Они не корректируют перебор семейств за все круги.""")
    return '\n\n'.join(parts+[details(n) for n in range(first+int(first==501),last+1)]).rstrip()+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    text = render(args.first)
    path = ROOT/f'OTCHET_krugi_{args.first}_{args.first+2}.md'
    if args.check:
        if path.read_text()!=text:
            raise ValueError('Расхождение отчёта')
    else:
        with path.open('x') as stream:
            stream.write(text)
    print(accounting(args.first))


if __name__=='__main__':
    main()
