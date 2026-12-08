"""K45b: таблица «рядом» — константа `para_smesh.SOSEDI` не обнуляется молча; мутант «лучшая пара повторена в списке» ловится тестом файла лучшей пары."""
import re

import pytest

from kontr_pr_k40 import PRAVILA
from moex_volatility.kontr.pravila import para_smesh as pm
from test_kontr_pr_k43_para import proverit_luchshuyu

NAZVANNYE = [("AI02", "AI02"), ("AI01", "AI01"), ("AG11", "AG11"), ("AG12", "AG12"), ("AD06", "AF05"), ("AC01", "AF05"), ("AD06", "I06"), ("AC01", "AC01"),
             ("AD06", "AD06"), ("AF05", "AF05"), ("I06", "I06")]


def _md():
    return (PRAVILA / "PARA_LUCHSHAYA.md").read_text(encoding="utf-8")


def test_konstanta_soderzhit_nazvannye_pary():
    assert list(pm.SOSEDI) == NAZVANNYE and len(set(pm.SOSEDI)) == len(pm.SOSEDI)


def test_mutant_luchshaya_povtorena_v_tablice():
    md = _md()
    s1, s2 = re.match(r"# Лучшая пара по правилу К-034: S1 (\S+) \+ S2 (\S+)\n", md).groups()
    stroka = next(x for x in md.split("\n") if x.startswith(f"{s1}/{s2} "))
    proverit_luchshuyu(md)                                              # исходный файл проходит
    with pytest.raises(AssertionError):
        proverit_luchshuyu(md.replace(stroka, stroka + "\n" + stroka, 1))


def test_mutant_pary_net_v_tablice():
    md = _md()
    stroka = next(x for x in md.split("\n") if x.startswith("AG12/AG12 "))
    with pytest.raises(AssertionError):
        proverit_luchshuyu(md.replace(stroka + "\n", "", 1))
