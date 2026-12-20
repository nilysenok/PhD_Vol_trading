"""Дополнение к ALLOW218 до START. Расчёт: python3 -B flow4.py launch218 218 01.

Первый вызов dev4 permit218 отклонён проверкой списка модулей dev4 до s.main.
Каталог 218/01 не появился, START, чтения панели и расчётов не было.
Отдельная точка входа для этой одной постановки вызывает ранее проверенные
permit218.setup и dev4.calc. Меняется только команда запуска.
"""
import sys
from unittest.mock import patch
import dev4
import permit218
from flow4 import s


def setup(stack):
    permit218.setup(stack)
    stack.enter_context(patch.object(s.series,'calc',dev4.calc))


if __name__=='__main__':
    dev4.demand(sys.argv[1:]==['218','01'],'only 218/01')
    s.main(218,'01',setup)
