"""Создать карточку серии до первого расчёта."""
import argparse
import sys
from .g005_outputs import ROOT,DATA


def card_path(n):
    return ROOT/f'kartochki/K{n+3}_{n+5}_krugi{n}_{n+2}.md'


def create(n,text):
    if n<141 or not text.strip() or any(f'{i}.' not in text for i in range(n,n+3)):
        raise ValueError('Нужны три нумерованные гипотезы')
    for i in range(n,n+3):
        if (ROOT/f'krug_{i}').exists() or (DATA/f'krug_{i}').exists():
            raise FileExistsError(i)
    header = f'# К{n+3}–{n+5}. Круги {n}–{n+2}\n\n'
    end = """
Гипотезы после просмотра full и теста 2019. Варианты
заданы до расчётов, показываем все без отбора по оценке.
Отдельный T2019. Full без 2022 по готовым прогнозам.
На круг три правила, 36 попыток, по 3 пары и 9 чисел
на сравниваемый период. Двусторонний DM–NW и Холм 3/9.
Подмена будущих входов и независимый пересчёт.
"""
    with card_path(n).open('x') as out:
        out.write(header+text.strip()+'\n'+end)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=int)
    create(parser.parse_args().first,sys.stdin.read())
