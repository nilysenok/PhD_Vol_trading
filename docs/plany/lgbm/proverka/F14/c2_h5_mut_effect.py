"""Мутанты слоя h5 на ПОЛНОМ ряду (описательно): якорь с окном +5 / +1 сессий вперёд; пара закрыта по d; w зафиксирован одним значением (0,5); якорь чужой бумаги (циклический сдвиг по алфавиту).
Что делает каждый с М17 full и с эффектом к GF175 — чтобы видеть, заметна ли утечка в самом числе."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import numpy as np
import pandas as pd

import h5lib as H
from h5lib import Q

P = H.panel()
FR = H.frames(P)
SD = H.SEEDS
rows = []


def eff(Gs, name, note=""):
    Lb = H.lossy(FR[0], Fs)
    Lc = H.lossy(FR[0], Gs)
    mb, mc = H.m17(Lb), H.m17(Lc)
    rows.append({"вариант": name, "М17_full": mc, "эффект_к_GF175_%": 100 * (1 - mc / mb), "max|Δ ln G| к честному": float(max(np.abs(np.log(g) - np.log(h)).max() for g, h in zip(Gs, G0))), "примечание": note})
    print(f"{name}: М17 {mc:.6f}, эффект {100 * (1 - mc / mb):+.3f} %, max|Δ ln G| к честному {rows[-1]['max|Δ ln G| к честному']:.4f} {note}")


la0 = Q.la_of(FR[0], Q.anchor_col(P))
Fs, G0, _ = Q.run_dev(FR, la0)
eff(G0, "честный")
for lead in (1, 5):
    la = Q.la_of(FR[0], Q.anchor_col(P, lead=lead))
    eff(Q.run_dev(FR, la)[1], f"мутант: якорь окно +{lead} сессий вперёд", "утечка якоря")
eff(Q.run_dev(FR, la0, closure="d")[1], "мутант: пара закрыта по дате d (не по t⁺)", "утечка веса")
eff(Q.run_dev(FR, la0, fixed=0.5)[1], "w = 0,5 фиксирован на все даты (без PIT-выбора)", "не утечка: фиксированное")
A = Q.anchor_col(P)
tk = sorted(set(A["ticker"]))
rot = {t: tk[(i + 1) % 17] for i, t in enumerate(tk)}
B = pd.concat([A[A["ticker"] == rot[t]].assign(ticker=t) for t in tk], ignore_index=True)
eff(Q.run_dev(FR, Q.la_of(FR[0], B))[1], "контроль: якорь чужой бумаги (сдвиг по алфавиту)", "плацебо")
pd.DataFrame(rows).to_csv("docs/plany/lgbm/proverka/F14/H5_MUTANTY_FULL.csv", index=False)
