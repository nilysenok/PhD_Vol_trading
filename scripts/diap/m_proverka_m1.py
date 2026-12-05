"""M8a, замечание 6 аналитика кода круга 3: таблицы M1 (`m_etalony`, `m_potolki`, `m_nizhnyaya_granica`, `m_nizhnyaya_po_bumagam`,
`m_ustojchivost_po_bumagam`, `m_ustojchivost_svodka`, `m_sdelki_konfiguracij`, `m_sdelki_vyvod`, `m_sdelki_ansambl`,
`m_pustye_yachejki`) сверяются с пересчётом тем же кодом, что строит их (m_diagnostika.py); ничего не пишется в проект.
Быстрый шаг: эталоны E1, E2 и потолки — из пересчёта круга 0 (один на цепочку, m_proverka_dop.krug0), V1/V0 L7 — из позиций L7,
нижняя граница — из сохранённых nizhnyaya_*.npy. Долгий шаг: пересчёт нижней границы (сверка с npy и таблицей по бумагам),
устойчивости ранга и числа сделок на окне (пул процессов, во временный каталог). Не сверяется: m_vremya_dvizhka.csv (секунды)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import m_diagnostika as D  # noqa: E402
import m_granicy as G  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
from m_proverka_dop import Net, krug0  # noqa: E402

IMYA = {"E1": "E1 движок: окно до T (честный)", "E2": "E2 движок: окно включает год (нечестный)",
        "V1": "V1 L7: ступенчатый отбор до 1 января Y (исходный код)", "V0": "V0 L7: окно включает год (исходный код)"}
DOPUSK = 1.5e-6  # файлы округлены до шести знаков: разность округления — до 1e-6


def sravnit(imya, tabl, novaya):
    """Net, если таблица tabl (папка) не равна novaya (DataFrame пересчёта) по столбцам, числу строк, тексту и числам (≤ 1.5e-6)."""
    a, b = pd.read_csv(Path(tabl) / imya), novaya.round(6).reset_index(drop=True)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        raise Net(f"{imya}: столбцы или число строк не равны пересчёту (файл {len(a)} строк, пересчёт {len(b)})")
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            raznost = np.nanmax(np.abs(a[c].astype(float).values - b[c].astype(float).values), initial=0.0)
            if not raznost <= DOPUSK or not np.array_equal(a[c].isna().values, b[c].isna().values):
                raise Net(f"{imya}: столбец {c} расходится с пересчётом на {raznost:.3g}")
        elif not (a[c].astype(str).values == b[c].astype(str).values).all():
            raise Net(f"{imya}: столбец {c} расходится с пересчётом (текст)")
    return len(a)


def _stroki(imya, z, celi):
    otkl, m, pl = M.mera(z, celi)
    return [{"stroka": imya, "strategiya": s, **dict(zip(M.POKAZ, z[s])), "mera": m, "planka": pl} for s in ("S5", "S6")]


def etalony_i_potolki(sohr, kesh, rf, celi):
    """({E1, E2}-таблица m_etalony, таблица m_potolki) из сохранённого пересчёта круга 0 и позиций L7."""
    e, potolki = {}, {}
    for d in sohr.values():
        v = d["opisanie"]
        if "potolok" in v:
            potolki[v["potolok"]] = d
        else:
            e["E2" if v.get("nechestnoe_okno") else "E1"] = d
    rows = _stroki(IMYA["E1"], e["E1"]["z"], celi) + _stroki(IMYA["E2"], e["E2"]["z"], celi)
    poz = pd.read_parquet(D.L7 / "pozicii_A_varianty.parquet")
    for var in ("V1", "V0"):
        rows += D._stroka(IMYA[var], {s: poz[(poz["variant"] == var) & (poz["strategy"] == sn)] for s, sn in M.STRAT}, rf, celi)[4]
    pot = [r for kod, (imya, _) in zip("abv", T.GRANICY_STROKI[1:4]) for r in _stroki(imya, potolki[kod]["z"], celi)]
    return pd.DataFrame(rows), pd.DataFrame(pot), e["E1"]["tablicy"], poz


def cherez_zapis(f, *a):
    """Вызов функции m_diagnostika, пишущей таблицы через D.zapis: записи перехватываются в словарь {имя файла: таблица}, файлы проекта
    не меняются. Возвращает (результат функции, словарь)."""
    zahvat, staraya = {}, D.zapis

    def lovit(df, imya):
        zahvat[imya] = df
        return df
    D.zapis = lovit
    try:
        return f(*a), zahvat
    finally:
        D.zapis = staraya


def nizhnyaya_iz_npy(kesh, papka):
    rows = []
    for s in kesh.strategii:
        arr = np.load(Path(papka) / f"nizhnyaya_{s}.npy")
        rows += [{"strategiya": s, "pokazatel": k, "konfiguracij": len(arr), **G.kvantili(arr[:, j])} for j, k in enumerate(G.KOLONKI6)]
    return pd.DataFrame(rows)


def sh_m1_bystrye(k):
    """Таблицы M1 без долгого счёта: m_etalony, m_potolki, m_nizhnyaya_granica (из npy), m_pustye_yachejki, m_sdelki_ansambl."""
    _, sohr, kesh, rf, celi = krug0(k)
    et, pot, e1, poz = etalony_i_potolki(sohr, kesh, rf, celi)
    n = sravnit("m_etalony.csv", k.tabl, et) + sravnit("m_potolki.csv", k.tabl, pot)
    n += sravnit("m_nizhnyaya_granica.csv", k.tabl, nizhnyaya_iz_npy(kesh, k.kesh))
    pust, _ = cherez_zapis(D.pustye_yachejki, rf)
    n += sravnit("m_pustye_yachejki.csv", k.tabl, pust)
    _, zahvat = cherez_zapis(D.vhody_pozicij, {"V1 L7": {s: poz[(poz["variant"] == "V1") & (poz["strategy"] == sn)] for s, sn in M.STRAT},
                                              "E1 движок": e1})
    n += sravnit("m_sdelki_ansambl.csv", k.tabl, zahvat["m_sdelki_ansambl.csv"])
    return f"5 таблиц M1 пересобраны и совпали (строк {n}); E1, E2, потолки — из пересчёта круга 0, нижняя граница — из сохранённых npy"


def sh_m1_dolgie(k):
    """Таблицы M1 с пересчётом: нижняя граница (сверка пересчитанных массивов с nizhnyaya_*.npy и обеих таблиц), устойчивость ранга
    по бумагам и сводка, число сделок на окне (m_sdelki_konfiguracij, m_sdelki_vyvod)."""
    _, _, kesh, rf, celi = krug0(k)
    processy = getattr(k, "processy", 4)
    with tempfile.TemporaryDirectory(prefix="m_proverka_m1_") as tmp:
        mas, z1 = cherez_zapis(D.nizhnyaya, kesh, rf, tmp)
        for s in kesh.strategii:
            if not np.array_equal(np.load(Path(tmp) / f"nizhnyaya_{s}.npy"), np.load(Path(k.kesh) / f"nizhnyaya_{s}.npy")):
                raise Net(f"nizhnyaya_{s}.npy не равен пересчёту")
        (ust, sd), z2 = cherez_zapis(D.ustojchivost, k.kesh, kesh, processy)
    _, z3 = cherez_zapis(D.sdelki_ansamblya, kesh, sd)
    n = sum(sravnit(i, k.tabl, t) for i, t in {**z1, **z2, **z3}.items())
    return f"{len({**z1, **z2, **z3})} таблиц M1 пересчитаны ({', '.join({**z1, **z2, **z3})}), строк {n}; npy нижней границы равны пересчёту"
