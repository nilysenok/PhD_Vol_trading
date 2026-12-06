"""K26: доля совпавших знаков по семействам — известный ответ, сумма = общая доля, ширина ≤ 60, ошибки, два мутанта. Придуманные данные во временном каталоге."""
import types
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import otchet_semejstva as sem

T, F = True, False
# вариант: (семейство, s | None — нет строки разработки или ворот)
ZAPISI = [("a1", "A", [T, T]), ("a2", "A", [T, F]), ("a3", "A", None), ("b1", "B", [F, F]), ("c1", "C", [T, T]), ("c2", "C", [T, T])]
PORYADOK_FAJLA = [("b1", "B"), ("a1", "A"), ("a2", "A"), ("a3", "A"), ("c1", "C"), ("c2", "C")]


def zn_i_d(tmp_path, fajl=PORYADOK_FAJLA, zapisi=ZAPISI):
    if fajl is not None:
        pd.DataFrame(fajl, columns=["variant", "semejstvo_otcheta"]).to_csv(tmp_path / "SEMEJSTVA_OTCHETA.csv", index=False)
    d = types.SimpleNamespace(v=types.SimpleNamespace(kat=Path(tmp_path)))
    return d, [({"variant": v}, 1, object(), object(), s) for v, _, s in zapisi]


def razobrat(stroki):
    blok = stroki[stroki.index("```") + 1:-1]
    return {r.split()[0]: r.split()[1:] for r in blok[1:]}


def test_izvestnyj_otvet_po_semejstvam_i_poryadok_po_faylu(tmp_path):
    d, zn = zn_i_d(tmp_path)
    st = sem.tablica(d, zn)
    t = razobrat(st)
    assert list(t) == ["B", "A", "C", "все"]                     # порядок — по первому появлению в файле
    assert t["A"] == ["3", "2/2", "1/2", "1/2"]                   # три открытых, у одного нет строк: знаменатель 2
    assert t["B"] == ["1", "0/1", "0/1", "0/1"]
    assert t["C"] == ["2", "2/2", "2/2", "2/2"]
    assert t["все"] == ["6", "4/5", "3/5", "3/5"]


def test_summa_po_semejstvam_ravna_obshchej_dole(tmp_path):
    d, zn = zn_i_d(tmp_path)
    t = razobrat(sem.tablica(d, zn))
    ok = [x[4] for x in zn if x[4] is not None]
    obshchaya = [f"{sum(s[0] for s in ok)}/{len(ok)}", f"{sum(s[1] for s in ok)}/{len(ok)}", f"{sum(all(s) for s in ok)}/{len(ok)}"]
    assert t["все"][1:] == obshchaya
    for i in (1, 2, 3):                                           # числители и знаменатели по семействам складываются в «все»
        chisl = sum(int(t[s][i].split("/")[0]) for s in "ABC")
        znam = sum(int(t[s][i].split("/")[1]) for s in "ABC")
        assert f"{chisl}/{znam}" == t["все"][i]
    assert sum(int(t[s][0]) for s in "ABC") == int(t["все"][0])


def mutant(tmp_path, staroe, novoe):
    """Модуль семейств с подложенной ошибкой: правит исходник и исполняет."""
    kod = Path(sem.__file__).read_text(encoding="utf-8")
    assert staroe in kod
    m = types.ModuleType("mutant")
    exec(compile(kod.replace(staroe, novoe), "mutant", "exec"), m.__dict__)
    return m


def test_mutant_znak_tolko_s1_pojman(tmp_path):
    d, zn = zn_i_d(tmp_path)
    m = mutant(tmp_path, "sum(all(s) for s in ok)", "sum(s[0] for s in ok)")
    assert razobrat(m.tablica(d, zn))["A"] != ["3", "2/2", "1/2", "1/2"]


def test_mutant_znamenatel_semejstva_vse_otkrytye_pojman(tmp_path):
    d, zn = zn_i_d(tmp_path)
    m = mutant(tmp_path, "n = len(ok)", "n = len(zn)")
    assert razobrat(m.tablica(d, zn))["A"] != ["3", "2/2", "1/2", "1/2"]


def test_shirina_ne_bolshe_60_a_dlinnaya_stroka_oshibka(tmp_path):
    d, zn = zn_i_d(tmp_path)
    assert max(len(r) for r in sem.tablica(d, zn)) <= 60
    dlinnoe = "x" * 50
    d2, zn2 = zn_i_d(tmp_path, [(v, dlinnoe) for v, _ in PORYADOK_FAJLA])
    with pytest.raises(ValueError, match="длиннее 60"):
        sem.tablica(d2, zn2)


def test_oshibka_variant_bez_semejstva_nazyvaetsya(tmp_path):
    d, zn = zn_i_d(tmp_path, PORYADOK_FAJLA[:-1])                 # c2 нет в файле
    with pytest.raises(ValueError, match="c2"):
        sem.tablica(d, zn)


def test_oshibka_net_fajla(tmp_path):
    d, zn = zn_i_d(tmp_path, None)
    with pytest.raises(FileNotFoundError, match="SEMEJSTVA_OTCHETA.csv"):
        sem.tablica(d, zn)
