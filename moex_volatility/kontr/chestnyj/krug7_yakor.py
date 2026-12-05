"""K11: якорь круга 7 — «50 лучших по t, усреднение, ничьи по меньшему индексу» через код круга 7 обязан дать строки Z03 из `KRUG_5.csv` (все три исполнения) и выбор Z03 из кэша круга 5.

Якорь — контроль кода: не вариант карточки, в `KRUG_7.csv` и в число попыток не входит (это повтор попыток 166–168). Определения — KRUG_7_opredeleniya.md, п. 3.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import krug2_tablicy as kt, krug7_karta as k7, krug7_tablicy as kt7, krug_mera as km, krug_tablicy

Z03 = "Z03"
POKAZATELI = [f"{s}_{k}" for s in ("S1", "S2") for k in km.KL] + ["korr_S1_S2", "mera_pct"]
KESH_Z03 = Path(__file__).resolve().parents[1] / "out/krug5"        # кэш выбора круга 5: z5_<sid>_<бумага>_e<e>_9.pkl → {год: {критерий: выбор}}


def nabory_z03(res_yakor, e, kesh5=KESH_Z03):
    """(сравнено клеток, из них равных) выбор якоря (`ks` по рангу) и Z03 из кэша круга 5 при исполнении e; кэша нет — (0, 0)."""
    sravneno = ravno = 0
    for (sid, t, g), r in res_yakor[(k7.YAKOR.nomer, e)]["vybory"].items():
        f = Path(kesh5) / f"z5_{sid}_{t}_e{e}_9.pkl"
        if f.exists():
            z = pickle.loads(f.read_bytes())[g]["t_godov"]
            sravneno += 1
            ravno += int(np.array_equal(np.asarray(z["ks"]), np.asarray(r["ks"])))
    return sravneno, ravno


def tablica_yakorya(res_yakor, df5, nichi5, kesh5=KESH_Z03):
    """3 строки якоря (столбцы `KRUG_7.csv`; `popytka` — номера Z03) и сверка: наибольшее расхождение 12 показателей, корреляции и меры с Z03 в `KRUG_5.csv`, доли ничьих (свои и круга 5), выбор клеток."""
    y = kt.pometit_vyrozhdennye(krug_tablicy.tablica_kruga([k7.YAKOR], res_yakor, {k7.YAKOR.nomer: "да"}, [k7.YAKOR]))
    ni = kt7.tablica_nichej([k7.YAKOR], res_yakor)
    rows = []
    for e, r in enumerate(y.itertuples()):
        z = df5[(df5.variant == Z03) & (df5.ispolnenie == r.ispolnenie)].iloc[0]
        n5 = nichi5[(nichi5.variant == Z03) & (nichi5.ispolnenie == r.ispolnenie)].iloc[0]
        sr, rv = nabory_z03(res_yakor, e, kesh5)
        rows.append({**r._asdict(), "popytka": int(z.popytka), "variant": Z03 + " (якорь)",
                     "maks_raznica_s_Z03": max(abs(getattr(r, c) - z[c]) for c in POKAZATELI), "vyrozhdennyj_Z03": z.vyrozhdennyj,
                     "dolya_nichej": float(ni.dolya_kletok_vse_ocenki_ravny.iloc[e]), "dolya_nichej_krug5": float(n5.dolya_kletok_vse_50_ocenok_ravny),
                     "nabory_sravneno_s_keshem_Z03": sr, "nabory_ravny_keshu_Z03": rv})
    return pd.DataFrame(rows).drop(columns="Index")
