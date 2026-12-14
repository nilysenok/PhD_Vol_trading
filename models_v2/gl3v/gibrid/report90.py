"""Диагностические отчёты, без смешивания с прогнозами."""
import argparse

import pandas as pd

from .report_g005 import table,accounting,ROOT,GOAL


def save(path,content,check):
    if check:
        if path.read_text()!=content:
            raise ValueError(path)
    else:
        with path.open('x') as out:
            out.write(content)


def report(n):
    rows = pd.read_csv(ROOT/f'krug_{n}/REZ.csv')
    if not rows.diagnostic_only.all() or len(rows)!=36:
        raise ValueError('Нарушена карточка')
    text = f'## Круг {n}. Только нижние границы\n'
    for name,p in rows.groupby('pravilo'):
        t = ['Срез     h   Цель   Граница    Разница  Нулей']
        excluded = False
        for period,tag in [('full','full'),('T2019','2019'),('full_bez2022','без22'),('extended','03.02')]:
            for h,g in zip((1,5,22),GOAL[3:] if period=='T2019' else GOAL[:3]):
                s = p[p.period.eq(period)&p.h.eq(h)]
                b = s.m17.item()
                excluded |= period in ('full','T2019') and b>g+1e-10
                t.append(f'{tag:7} {h:2}  {g:.3f}  {b:.6f}  {b-g:+.6f}  {s.free.item():5}')
        state = 'исключено' if excluded else 'вопрос открыт'
        text += f'\n{name}. Достижение всех целей в классе — {state}.\n'+table(t)
    return text


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    blocks = []
    for n in (90,91,92):
        text = report(n)
        d = ROOT/f'krug_{n}'
        if args.local:
            save(d/'OTCHET.md',text,args.check)
            note = f'''# Круг {n}. Передача

Только диагностика К{n+3}. 36 расчётов, 3 пары и 9 чисел
на период. Прогнозов и изменений определения нет.
Проверить python3 -m models_v2.gl3v.gibrid.krug90_92 {n} --check
'''
            save(d/'PEREDACHA.md',note,args.check)
        blocks.append(text)
    if not args.local:
        head = (ROOT/'SVODKA_90_92.md').read_text()
        save(ROOT/'OTCHET_krugi_90_92.md','\n'.join([head,accounting(90)]+blocks),args.check)
