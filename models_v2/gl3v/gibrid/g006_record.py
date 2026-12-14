"""Запись результатов каждого круга до сводного отчёта."""
import argparse
from .round_report import ROOT,save,card_path,details,svod


def record(i,check=False):
    if i<510:
        raise ValueError(i)
    n = i-i%3
    d = ROOT/f'krug_{i}'
    save(d/'OTCHET.md',f'# Круг {i}\n\n'+details(i),check)
    msg = f"""# После круга {i}

Карточка {card_path(n).name}. 36 попыток.
Три пары и девять чисел в каждом из двух срезов.
Идея после full и 2019. Выбора основной версии нет.
Сверка серии — python3 -m models_v2.gl3v.gibrid.round_batch {n} --only {i} --check
Независимый вердикт ведётся в proverka отдельно.
"""
    save(d/'PEREDACHA.md',msg,check)
    s = svod(listy=((f'k{i}',f'krug_{i}',f'K{i+3}'),),zapis=not check)
    if s[f'k{i}'] not in (['уже есть'] if check else ['добавлен','уже есть']):
        raise ValueError(s)
    print(s)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('n',type=int)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    record(args.n,args.check)
