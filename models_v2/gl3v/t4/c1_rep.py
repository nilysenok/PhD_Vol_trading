"""Цикл 1 гибрида: таблицы и отчёт C1_DEV.md из сохранённых `C1_unit_h<h>_<scale>.pkl`.

  python3 -W ignore -m models_v2.gl3v.t4.c1_rep          # пишет таблицы и отчёт (только новые файлы)
  python3 -W ignore -m models_v2.gl3v.t4.c1_rep --check  # пересобирает в памяти и сверяет с файлами, ничего не пишет
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t4 import c1_data as D, c1_final as FIN, c1_out as O

SC = ("O", "C")
V1C0 = O.ROOT / "docs/otchety/gl3v/T4/C0/C0_V1_table.csv"


def load(sc: str, h: int, rev: str = "") -> dict:
    with open(O.DATA / f"C1_unit_h{h}_{sc}{rev}.pkl", "rb") as f:
        return pickle.load(f)


def _wide(u: dict) -> tuple:
    fr = pd.DataFrame(u["key"])
    L = evalq.align({k: D.series(fr, v) for k, v in u["series"].items()})
    return fr, L


def n_written() -> int:
    """N программы, зафиксированный при записи `C1_STATS.csv`; растёт от записей других команд, поэтому не из живого реестра."""
    p = O.DOC / "C1_STATS.csv"
    if not p.exists():
        return FIN.n_program()
    n = pd.read_csv(p)["N"].unique()
    if len(n) != 1:
        raise SystemExit("C1_STATS: N не единственный")
    return int(n[0])


def tables(n_prog: int | None = None, scales: tuple = SC, rev: str = "") -> dict:
    """Таблицы цикла из `C1_unit_h<h>_<scale><rev>.pkl`; `scales`/`rev` — для ревизии r2 (только шкала С, `c1_r2`)."""
    n_prog = FIN.n_program() if n_prog is None else n_prog
    t_main, t_year, t_tick, t_ctl, t_stat, t_r1, fam = [], [], [], [], [], [], []
    empty_chain = set()  # (шкала, h) с пустой цепочкой: F ≡ B0, улучшения гибрида нет
    v1 = pd.read_csv(V1C0, index_col=0)
    for sc in scales:
        for h in O.H:
            u = load(sc, h, rev)
            fr, L = _wide(u)
            d1 = u["d1"]
            if not u["chain"]:
                empty_chain.add((sc, h))
            by_y, by_t = evalq.by_year(L, list(u["series"])), evalq.by_ticker(L, list(u["series"]))
            best_ml = min(d1["X"], d1["L"])
            row = dict(scale=sc, h=h, branch=u["branch"], B0=u["b0"], chain="+".join(u["chain"]) or "-", D1_H=d1["H"], D1_X=d1["X"], D1_L=d1["L"],
                       D1_V1c=d1["V1c"], D1_V1c_F2=d1["V1c_F2"], D1_F=d1["F"], D1_C1=d1["C1"],
                       dF_vs_H_pct=100 * (d1["F"] / d1["H"] - 1), dF_vs_bestML_pct=100 * (d1["F"] / best_ml - 1), dF_vs_V1c_pct=100 * (d1["F"] / d1["V1c"] - 1))
            if sc == "O":
                for k, nm in (("V1-R", "V1R"), ("V1-F0", "V1F0")):
                    row[f"D1_{nm}_C0"] = float(v1[(v1.index == k) & (v1["h"] == h)]["D1_dev"].iloc[0])
            t_main.append(row)
            for y in by_y.index:
                t_year.append(dict(scale=sc, h=h, year=int(y), **{k: by_y.loc[y, k] for k in by_y.columns}))
            for t in by_t.index:
                t_tick.append(dict(scale=sc, h=h, ticker=t, **{k: by_t.loc[t, k] for k in ("H", "X", "L", "F", "C1", "V1c")}))
            c2 = u["c2"]
            t_ctl.append(dict(scale=sc, h=h, D1_C1=d1["C1"], C2_p=(c2["p"] if c2 else np.nan), C2_n_le=(c2["n_le"] if c2 else np.nan),
                              C2_mean_perm=(float(np.mean(c2["d1_perm"])) if c2 else np.nan), D1_W1p=d1.get("W1p", np.nan), D1_P1e=d1.get("P1e", np.nan),
                              D1_X1n=d1.get("X1n", np.nan), D1_W1s=d1.get("W1s", np.nan), D1_D1r=d1.get("D1r", np.nan),
                              ablations=";".join(f"{a['dropped']}:{a['delta_pct']:+.2f}%" for a in u["abl"]) or "-"))
            for r in u["rows"]:
                t_r1.append(dict(scale=sc, h=h, **{k: v for k, v in r.items() if k not in ("scale", "h") and not isinstance(v, (dict, list, np.ndarray))}))
            for r in FIN.family(fr, u["series"]["F"], {k: u["series"][k] for k in "HXL"}, h):
                same = bool(np.array_equal(np.asarray(u["series"]["F"]), np.asarray(u["series"][r["base"]])))
                if same:
                    r.update(mean_diff=0.0, t_nw=0.0, p1=1.0, p2=1.0, t_simple=0.0)
                fam.append(dict(scale=sc, identical=same, **r))
    st = pd.DataFrame(fam)
    out = []
    for sc, g in st.groupby("scale", sort=False):
        out += FIN.holm_rows(g.to_dict("records"), n_prog)
    for r in out:  # F ≡ B0: «HAR-J лучше ML-канала» — не улучшение гибрида, подтверждения нет (№ 216 б)
        if (r["scale"], r["h"]) in empty_chain:
            r["confirmed"] = False
    return dict(main=pd.DataFrame(t_main), years=pd.DataFrame(t_year), tickers=pd.DataFrame(t_tick), controls=pd.DataFrame(t_ctl),
                stats=pd.DataFrame(out), r1=pd.DataFrame(t_r1), n_prog=n_prog)


NAMES = dict(main="C1_TABLE", years="C1_YEARS", tickers="C1_TICKERS", controls="C1_CONTROLS", stats="C1_STATS", r1="C1_R1")


def md(t: dict) -> str:
    f = lambda d: d.round(4).to_markdown(index=False)  # noqa: E731
    m, s = t["main"], t["stats"]
    txt = [f"# Гибрид (команда 4), цикл 1, dev 2017–2021, D1 (QLIKE, среднее годовых, 17 бумаг)",
           "", "Статус: разработка 2018–2021 (2017 — прогрев), до открытия теста; карточка `C1_CARD.md` sha256 " + O.registered_card_sha() + " (при регистрации, до расчёта); код sha256 " + O.registered_code_sha(),
           "Ворота П-1 (Σr² M10 = RV шкалы О) провалены (`C1_GATE_P1.csv`): ступени W, U, D, G, X считались на шкале С (RV основной сессии 10:00–18:40), "
           "каналы пересчитаны множителем L1. Шкалы О и С не сопоставимы: сравнивать D1 можно только внутри одной шкалы.",
           "V7 не запускался: три id (T4.V7, h = 1, 5, 22) зарезервированы в реестре (Q-T4-3).", "",
           "## Главная таблица D1 dev", f(m), "", "## Статистика F против каналов (DM Ньюи–Уэст, односторонний p; Холм по 9 на шкалу; N программы %d)" % t["n_prog"], f(s),
           "", "## Правило R1 по ступеням", f(t["r1"]), "", "## Контроли и абляции", f(t["controls"]), "",
           "## По годам (QLIKE)", f(t["years"]), "", "## По бумагам (QLIKE 2017–2021)", f(t["tickers"])]
    return "\n".join(txt) + "\n"


TOL = 1e-12


def same_table(saved: pd.DataFrame, new: pd.DataFrame, tol: float = TOL) -> bool:
    """Сохранённая таблица = пересобранной: те же столбцы и число строк; числа — с допуском `tol` (abs и rel); остальные столбцы
    (`confirmed`, `accepted`, имена, цепочки) — точно, по тексту значения."""
    if list(saved.columns) != list(new.columns) or len(saved) != len(new):
        return False
    for c in saved.columns:
        a, b = saved[c], new[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(b):
            if not np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=tol, atol=tol, equal_nan=True):
                return False
        elif not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
            return False
    return True


def main(argv: list) -> None:
    if "--check" in argv:
        n_w = n_written()
        t = tables(n_w)
        bad = ["N записи больше N реестра"] if n_w > FIN.n_program() else []
        for k, nm in NAMES.items():
            p = O.DOC / f"{nm}.csv"
            if not p.exists() or not same_table(pd.read_csv(p), t[k]):
                bad.append(nm)
        p = O.DOC / "C1_DEV.md"
        if not p.exists() or p.read_text(encoding="utf-8") != md(t):
            bad.append("C1_DEV.md")
        print("отчёт: расхождения " + ", ".join(bad) if bad else "отчёт: сверка ок")
        sys.exit(1 if bad else 0)
    t = tables()
    for k, nm in NAMES.items():
        O.write_new(t[k], O.DOC / f"{nm}.csv")
    O.write_text_new(md(t), O.DOC / "C1_DEV.md")
    print(t["main"].round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
