"""T62: мутанты проверки корреляций лучшей пары (пара из разных вариантов): подмена числа и «не посчитано» в блоке открытого периода ловятся."""
import re

import pytest

from kontr_pr_k40 import PRAVILA
from test_kontr_pr_k43_para import OTKRYTYE, _blok_perioda, proverit_korrelyacii, proverit_luchshuyu


def _md():
    return (PRAVILA / "PARA_LUCHSHAYA.md").read_text(encoding="utf-8")


def _para(md):
    return re.match(r"# Лучшая пара по правилу К-034: S1 (\S+) \+ S2 (\S+)\n", md).groups()


def _zamenit(md, zag, nachalo, novaya):
    b = _blok_perioda(md, zag)
    st = next(s for s in b if s.startswith(nachalo))
    return md.replace(zag + "\n```\n" + "\n".join(b), zag + "\n```\n" + "\n".join(novaya(s) if s == st else s for s in b), 1)


@pytest.mark.parametrize("zag,_", OTKRYTYE)
@pytest.mark.parametrize("nachalo", ["корреляция S1–S2", "по полному ряду"])
def test_mutant_chislo_zameneno(zag, _, nachalo):
    md = _md()
    s1, s2 = _para(md)
    assert s1 != s2
    proverit_korrelyacii(md, s1, s2)
    mut = _zamenit(md, zag, nachalo, lambda s: s[:-5] + "0.123")
    assert mut != md
    with pytest.raises(AssertionError):
        proverit_korrelyacii(mut, s1, s2)
    with pytest.raises(AssertionError):
        proverit_luchshuyu(mut)


@pytest.mark.parametrize("zag,_", OTKRYTYE)
@pytest.mark.parametrize("nachalo", ["корреляция S1–S2", "по полному ряду"])
def test_mutant_ne_poschitano(zag, _, nachalo):
    md = _md()
    s1, s2 = _para(md)
    mut = _zamenit(md, zag, nachalo, lambda s: s[:-5].rstrip() + "  не посчитано")
    assert mut != md
    with pytest.raises(AssertionError):
        proverit_korrelyacii(mut, s1, s2)
    with pytest.raises(AssertionError):
        proverit_luchshuyu(mut)
