"""Publish all development centres, not just survivors."""
from pathlib import Path
import json

BASE = Path(__file__).parent
STATE = BASE.parent/'state'
K = 100/17
MECHANISMS = {
    100:'Сигналы на объёмах',101:'Распределение оборота',102:'Управление удержанием',
    103:'Отбор входов',104:'Структурные выходы',105:'Ценность продолжения',
    106:'Смешивание книг',107:'Обучаемая прибыль',109:'Диагностика, строгий технический отказ',
    110:'Первая точка и оборот',112:'Проверки бара и подтверждений',
    113:'Перенос с фоновых примеров',114:'Последовательность голосов',
    115:'Распределение после пробоя',116:'Ускорение объёма',117:'Порядок цен',
    118:'Стороны пробоя',119:'Вечерние события',120:'Крупные бары',121:'Изменение доли'}


def render():
    data = json.loads((STATE/'retro_detail.json').read_text())
    lines = ['# Все 120 центров на R','',
        'Условия одного центра проверены вместе. Порядок столбцов',
        'первой таблицы — запас Sharpe над 1,5, минимальный годовой',
        'Sharpe, запас по мере в п.п., по просадке в п.п. и по Sharpe',
        'без лучших 5%. Минус означает отказ. Нулевой год тоже отказ.',
        'Решение по числам до округления. Буквы Ш Г М П Б в том же',
        'порядке, плюс означает только первичный допуск.','',
        'Вторая таблица даёт вклады в п.п. за семь лет с делением',
        'на 17. Итог после комиссий, величина комиссий, ночной гэп,',
        'сумма по синхронным датам, остаток после снятия целых сделок',
        'и количество прибыльных бумаг. Столбцы перекрываются.',
        'Третья показывает крупнейший и наименьший вклады бумаг,',
        'худшую дату портфеля и её результат. При одинаковых значениях',
        'берём первую бумагу по алфавиту. При пустой книге прочерк.','',
        '[Подробности по ID](../state/retro_detail.json).',
        'C108 и C111 без запуска, C109 только диагностика.',
        'C100–102 по нормализованному повтору.']
    for n,label in MECHANISMS.items():
        subset = [(k[5:],v) for k,v in data.items() if k.startswith(f'C{n}:')]
        assert len(subset)==6
        lines += [f'## C{n}. {label}','```text','Центр       Ш        Г        М        П        Б  Отказ']
        for k,r in subset:
            a = r['margin']
            gaps = [a['sharpe'],a['years'],100*a['measure'],a['drawdown'],a['without_best5']]
            flags = [r['passed'][q] for q in ['sharpe','years','measure','drawdown','without_best5']]
            why = ''.join(c for c,ok in zip('ШГМПБ',flags) if not ok) or '+'
            lines.append(k+' '+' '.join(f'{v:8.3f}' for v in gaps)+'  '+why)
        lines += ['Центр    Итог     Ком.     Ночь    Синхр.  Остаток   N+']
        for k,r in subset:
            a = r['daily']
            sums = [a['net'],a['fees'],r['bars']['gapnight'],a['sync_loss'],r['trades']['rest']]
            good = sum(x>0 for x in r['slices']['tickers'].values())
            lines.append(k+' '+' '.join(f'{K*v:8.2f}' for v in sums)+f'   {good:2d}')
        lines += ['Центр    Макс.         Мин.        Дата         Итог']
        for k,r in subset:
            a = r['daily']
            x = r['slices']['tickers']
            u,v = max(x,key=x.get),min(x,key=x.get)
            lines.append(f"{k}  {u:4} {x[u]*K:7.3f} {v:4} {x[v]*K:7.3f}  "
                         f"{a['worst_date']}  {a['worst']*K:7.3f}" if a['entries'] else k+'  —')
        lines += ['```']
    return '\n'.join(lines).replace('В margins','В margin')


if __name__=='__main__':
    text = render()
    assert max(len(row) for row in text.splitlines() if row.startswith(('S5-','S6-','Центр')))<=60
    path = BASE/'retro_centres.md'
    if path.exists():
        assert path.read_text()==text
    else:
        with path.open('x') as out:
            out.write(text)
