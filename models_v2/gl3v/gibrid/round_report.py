"""Регистрация, отчёт и передача после параллельной серии."""
import argparse

import pandas as pd

from .report_g005 import ROOT,details,render,accounting
from .round_card import card_path
from .svod_reestrov import svod,LISTY_ITOG140


def save(path,text,check):
    if check or path.exists():
        if path.read_text()!=text:
            raise ValueError(path)
    else:
        with path.open('x') as out:
            out.write(text)


def report(n,check):
    if n<141 or not card_path(n).exists():
        raise ValueError(n)
    last = n+2
    for i in range(n+int(n==501),last+1):
        d = ROOT/f'krug_{i}'
        for key in ('REZ','DM_BENCHMARKS','BASELINE_COMPARISON','ZNACH'):
            if not (d/f'{key}.csv').exists():
                raise FileNotFoundError(d/key)
        attempts = pd.read_csv(d/f'POPYTKI_k{i}.csv')
        openings = pd.read_csv(d/f'OTKRYTIYA_k{i}.csv')
        if len(attempts)!=36 or len(openings)!=18:
            raise ValueError('Нарушена регистрация')
    for i in range(n+int(n==501),last+1):
        d = ROOT/f'krug_{i}'
        save(d/'OTCHET.md',f'# Круг {i}\n\n'+details(i),check)
        msg = f"""# После круга {i}

Карточка {card_path(n).name}. 36 попыток.
Три пары и девять чисел в каждом из двух срезов.
Идея после full и 2019. Выбора основной версии нет.
Сверка серии — python3 -m models_v2.gl3v.gibrid.round_batch {n} --check
Независимый вердикт ведётся в proverka отдельно.
"""
        if i>=502:
            msg = msg.replace(f'{n} --check', f'{n} --only {i} --check')
        if i in (499,500):
            msg += f'Повтор по K502R_503R.md. Первичный расчёт в initial{i}.\n'
        if i==439:
            msg += 'Повтор по K442R_krug439.md. Первичный расчёт в initial439.\n'
        if i==453:
            msg += 'Повтор по K456R_krug453.md. Первичный расчёт в initial453.\n'
        if i==421:
            msg += 'Повтор по K424R_krug421.md. Первичный расчёт в initial421.\n'
        if i==407:
            msg += 'Повтор по K410R_krug407.md. Первичный расчёт в initial407.\n'
        save(d/'PEREDACHA.md',msg,check)
    all_lists = LISTY_ITOG140+tuple((f'k{i}',f'krug_{i}',f'K{i+3}') for i in range(141,last+1))
    if last>=407:
        initial = svod(listy=(('k407','initial407/krug_407','K410'),),zapis=False)
        if initial['k407']!='уже есть':
            raise ValueError('Не подтверждён первичный журнал 407')
        all_lists = tuple((name,folder,'K410R' if name=='k407' else card)
                          for name,folder,card in all_lists)
    if last>=421:
        initial = svod(listy=(('k421','initial421/krug_421','K424'),),zapis=False)
        if initial['k421']!='уже есть':
            raise ValueError('Не подтверждён первичный журнал 421')
        all_lists = tuple((name,folder,'K424R' if name=='k421' else card)
                          for name,folder,card in all_lists)
    if last>=439:
        initial = svod(listy=(('k439','initial439/krug_439','K442'),),zapis=False)
        if initial['k439']!='уже есть':
            raise ValueError('Не подтверждён первичный журнал 439')
        all_lists = tuple((name,folder,'K442R' if name=='k439' else card)
                          for name,folder,card in all_lists)
    if last>=453:
        initial = svod(listy=(('k453','initial453/krug_453','K456'),),zapis=False)
        if initial['k453']!='уже есть':
            raise ValueError('Не подтверждён первичный журнал 453')
        all_lists = tuple((name,folder,'K456R' if name=='k453' else card)
                          for name,folder,card in all_lists)
    if last>=500:
        for i in (499,500):
            key = f'k{i}'
            initial = svod(listy=((key,f'initial{i}/krug_{i}',f'K{i+3}'),),zapis=False)
            if initial[key]!='уже есть':
                raise ValueError(f'Не подтверждён первичный журнал {i}')
            all_lists = tuple((name,folder,f'K{i+3}R' if name==key else card)
                              for name,folder,card in all_lists)
    state = svod(listy=all_lists,zapis=not check)
    if any(state[f'k{i}']=='нет файлов' for i in range(n,last+1)) or 'РАСХОДИТСЯ' in state.values() or (check and 'добавлен' in state.values()):
        raise ValueError('Нарушена история')
    save(ROOT/f'OTCHET_krugi_{n}_{last}.md',render(n),check)
    print(accounting(n))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    report(args.first,args.check)
