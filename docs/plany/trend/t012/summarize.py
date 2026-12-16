from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'t011'))
"""Append-only analytical record, one report for each closed development round."""
import json,sys,subprocess
from control import pd
from metrics import check_peer


def fmt(x):
    return '−∞' if x is None else f'{x:+.3f}'


def summary(n):
    check_peer(n)
    d=HERE/f'R{n}'
    results=json.loads((d/'result.json').read_text())
    block=json.loads((d/'detail.json').read_text())
    commit=subprocess.check_output(['git','log','-1','--format=%h','--',str(d/'before.md')],text=True).strip()
    out=[f'# Круг {n} · 16.12.2026 · {commit}', '', (d/'notes.md').read_text().strip(),'',
         '## Проверка и карта рисков','',
         'Только 2015–2021. Прирост доходности и вклады в п. п.',
         'Окна H1/H2 означают 2015–2018 и 2019–2021. У S4 ряд 131.',
         'Цели на двух окнах отбора не проверялись. См. PLAN.md.',
         'Четыре столбца факта S3 и прирост доходности к 131.','',
         '```','Код    Шарп    Год   Прос.  Дни+      H1      H2',
         '131   1.161  22.66 −18.30 52.99    0.00    0.00']
    for name,r in results.items():
        a=r['metrics']
        s=a['full']
        out.append(f"{name} {s['sharpe']:7.3f} {s['ret']:6.2f} {s['dd']:6.2f} {s['wr']:5.2f} {a['h1']['dr']:7.2f} {a['h2']['dr']:7.2f}")
    out.extend(['```',''])
    for name,r in results.items():
        a=block[name]
        m=r['metrics']
        g=r['gate']
        k=m['full']
        t=a['trade']
        tau=pd.read_csv(d/f'{name}_stock.csv')
        worst=tau.loc[tau.drawdown.idxmin()]
        gain=tau.loc[tau.delta.idxmax()]
        loss=tau.loc[tau.delta.idxmin()]
        reg=list(a['regimes'].values())
        out.extend([f'### {name}', '',
            'Причины отказа — '+', '.join(r['fail'])+'.' if r['fail'] else 'Прошёл численные фильтры. Требуется проверка допуска.',
            f"Месяцы/бумаги {g['h1']['months']}/{g['h1']['stocks']} и {g['h2']['months']}/{g['h2']['stocks']}.",
            f"Нижняя граница {fmt(g['q3'])}, при 30 проверках {fmt(g['q30'])}.",
            f"Худший прирост без года {min(m['omit'+str(y)]['dr'] for y in range(2015,2022)):+.3f}, соседнее исполнение {fmt(k['dn'])}.",
            f"Интервал парной разницы за год {fmt(a['interval'][0])}…{fmt(a['interval'][1])}.",
            f"Вклад к базе за весь срок от {loss.ticker} {fmt(loss.delta)} до {gain.ticker} {fmt(gain.delta)}.",
            f"При прошлом росте индекса {fmt(reg[-1]['delta'])}, иначе {fmt(reg[0]['delta'])}.",
            f"При равной экспозиции {fmt(a['equal_exposure'])}. Доля капитала {a['exposure']:.1%}.",
            f"Просадка портфеля {a['portfolio_dd']:.2f} от {a['peak']} до {a['bottom']},",
            f"восстановление {a['recovery'] or 'за окном'}. Главный вклад {worst.ticker} {fmt(worst.drawdown)}.",
            f"Вместе с S4 убыточно {a['joint']} из {a['neg']}, корреляция {a['rho4']:.3f}.",
            f"Завершено {t['completed']}, открыто {t['open_end']}. Верхние {t['top_n']} дали {t['top_share']:.1%} итога",
            f"и {t['share_winners']:.1%} выигрышей. Остальные {t['remainder']:+.2f}. Медиана {t['days_bars_median']} баров.",
            f"Между сессиями {fmt(t['overnight'])}, выплаты {fmt(t['div'])}, комиссии {t['fees']:.2f}.",
            f"Без дивидендов прирост за год {fmt(a['annual_delta']['no_div'])},",
            f"без верхних сделок {fmt(a['annual_delta']['no_top'])}, двойная плата {fmt(a['annual_delta']['double_fee'])}.",
            f"Сдвиг входа даёт прирост {fmt(a['annual_delta']['lag_in'])}, выхода {fmt(a['annual_delta']['lag_out'])}.",
            f"DSR разработки {a['dsr']['dsr']:.5f} при N = {a['dsr']['N']}.",''])
    out.extend(['Независимая сверка дневных метрик, исключений лет и бутстрапа',
        'пройдена. Три опыта, без открытия. Детали в result.json, detail.json,',
        'файлах stock и trades, сверка в peer. Ограничения в общем отчёте.'])
    (d/'after.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__':summary(int(sys.argv[1]))
