"""A: напечатанные числа — в одном месте (docs/plany/diap/napechatano_A.csv, a_obshchee.napechatano).

Файл = слова владельца (блок Д-006 в ZHURNAL.md, разобраны все 13 чисел) = константы l2_metriki = то, что видит L6.
Подложенная ошибка «61,4 → 61,3» (M8 круга 3, раньше проходила всё) обязана ловиться.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOREN / "scripts/diap"))
import a_obshchee as G  # noqa: E402
import l2_metriki as M  # noqa: E402
import l6_tabl as T  # noqa: E402

ZHURNAL = KOREN / "docs/plany/diap/ZHURNAL.md"
POKAZATELI = ("sharpe", "ann_ret_pct", "exposure", "trades_yr", "max_dd_pct", "win_rate")
PORYADOK = [(st, k) for st in ("S5", "S6") for k in POKAZATELI] + [("S5-S6", "korrelyaciya")]  # порядок чисел в словах владельца


def chisla_zhurnala(tekst=None):
    """13 чисел строки «Цель — A как напечатано: …» в порядке записи: [(значение, знаков после запятой)]; минус — «−» или «-»."""
    if tekst is None:
        tekst = next(s for s in ZHURNAL.read_text(encoding="utf-8").splitlines() if "Цель — A как напечатано" in s)
    rest = tekst.split("напечатано:", 1)[1]
    return [(float(m.replace("−", "-").replace(",", ".")), len(m.split(",")[1])) for m in re.findall(r"[−-]?\d+,\d+", rest)]


def sravnit_s_zhurnalom(nap, zhurnal):
    """Расхождения между словарём напечатанного и числами журнала (значение и знаки после запятой); пусто — совпало."""
    if len(zhurnal) != len(PORYADOK):
        return [f"в журнале {len(zhurnal)} чисел, нужно {len(PORYADOK)}"]
    return [f"{k}: файл {nap[k]}, журнал {z}" for k, z in zip(PORYADOK, zhurnal) if nap[k] != (z[0], z[1])]


def test_napechatano_sovpadaet_so_slovami_vladeltsa_d006():
    """Все 13 значений и число знаков файла = числа строки «Цель — A как напечатано» блока Д-006 в журнале."""
    nap = G.napechatano()
    assert len(chisla_zhurnala()) == 13 and len(nap) == 13
    assert sravnit_s_zhurnalom(nap, chisla_zhurnala()) == []


def test_napechatano_podlozhennaya_oshibka_61_3_lovitsya(tmp_path):
    f = pd.read_csv(G.F_NAPECHATANO)
    f.loc[(f.strategiya == "S6") & (f.pokazatel == "win_rate"), "znachenie"] = 61.3
    f.to_csv(tmp_path / "n.csv", index=False)
    bad = sravnit_s_zhurnalom(G.napechatano(tmp_path / "n.csv"), chisla_zhurnala())
    assert len(bad) == 1 and "S6" in bad[0] and "61.3" in bad[0]


def test_napechatano_chislo_znakov_i_znak_minus_lovyatsya(tmp_path):
    f = pd.read_csv(G.F_NAPECHATANO)
    f.loc[(f.strategiya == "S5") & (f.pokazatel == "max_dd_pct"), "znachenie"] = 1.9  # перепутанный знак просадки
    f.loc[(f.strategiya == "S5-S6"), "znakov_posle_zapyatoj"] = 1
    f.to_csv(tmp_path / "n.csv", index=False)
    bad = sravnit_s_zhurnalom(G.napechatano(tmp_path / "n.csv"), chisla_zhurnala())
    assert len(bad) == 2


def test_chisla_zhurnala_razbor_izvestnyj_otvet():
    z = chisla_zhurnala("- Ъ Цель — A как напечатано: S5 Шарп 1,28; просадка −1,9%; доля 57,8%. S6: 2,06; 3,7%; 3,1%; 2,0; −4,7%; 61,4%. Корреляция 0,21.")
    assert z == [(1.28, 2), (-1.9, 1), (57.8, 1), (2.06, 2), (3.7, 1), (3.1, 1), (2.0, 1), (-4.7, 1), (61.4, 1), (0.21, 2)]


def test_napechatano_ne_13_strok_otkaz(tmp_path):
    f = pd.read_csv(G.F_NAPECHATANO)
    f.iloc[:-1].to_csv(tmp_path / "12.csv", index=False)
    with pytest.raises(G.Otkaz, match="13"):
        G.napechatano(tmp_path / "12.csv")
    pd.concat([f.iloc[:-1], f.iloc[[0]]]).to_csv(tmp_path / "dubl.csv", index=False)  # 13 строк, но одна повторена
    with pytest.raises(G.Otkaz):
        G.napechatano(tmp_path / "dubl.csv")


def test_napechatano_konstanty_l2_metriki_ravny_faylu():
    """l2_metriki (чужой лист) хранит свои константы подхода A; они обязаны быть равны файлу."""
    nap = G.napechatano()
    for st in ("S5", "S6"):
        assert M.PRINT_SH[st]["A"] == nap[(st, "sharpe")][0]
        for k, v in M.PRINT_A[st].items():
            assert v == nap[(st, k)][0], (st, k)
    assert M.PRINT_CORR == nap[("S5-S6", "korrelyaciya")][0]


def test_napechatano_l6_chitaet_tolko_fayl():
    nap = G.napechatano()
    for st in ("S5", "S6"):
        assert T.PRINT[st] == {k: nap[(st, k)][0] for k in POKAZATELI}
    assert T.PRINT_CORR == nap[("S5-S6", "korrelyaciya")][0]
    assert T.DEC == {**{k: nap[("S5", k)][1] for k in POKAZATELI}, "korrelyaciya": 2}
    assert nap[("S5", "sharpe")][1] == nap[("S6", "sharpe")][1] and all(nap[("S5", k)][1] == nap[("S6", k)][1] for k in POKAZATELI)


def test_napechatano_v_kode_l6_net_vpisannyh_chisel():
    """В scripts/diap/l6_*.py нет напечатанных чисел (1.28, 57.8, 61.4 …) — они только в napechatano_A.csv."""
    for p in sorted((KOREN / "scripts/diap").glob("l6_*.py")):
        for chislo in ("1.28", "2.06", "57.8", "61.4", "-1.9", "-4.7"):
            assert not re.search(rf"(?<![\d.]){re.escape(chislo)}(?![\d])", p.read_text(encoding="utf-8")), (p.name, chislo)
