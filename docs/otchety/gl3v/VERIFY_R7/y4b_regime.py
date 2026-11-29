"""Р5-VER7: блок В9 (режимы по терцилям RV рынка) и У3 H1.8 — пробная реконструкция определения по тексту блока; проверка на HAR-J (не менялся)
и затем на гибриде h5. Определение (PROTOKOL разд. 4, как в тексте В9): режим даты d — терциль mkt_d = среднее по бумагам RV дня d (RV строки предыдущей даты ряда h=1);
пороги — терцили значений mkt до d включительно, история >= 250 дат, раньше — «не определён». Запуск: python3 -W ignore y4b_regime.py"""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
MOD = ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]
f1 = frames[1]["HAR-J"]
dts = np.sort(f1.date.unique())
mk = f1.groupby("date").rv.mean().reindex(dts)
mkt = pd.Series(np.r_[np.nan, mk.to_numpy()[:-1]], index=dts)   # RV рынка дня d = цель строки предыдущей даты


def regimes(variant):
    lab = {}
    v = mkt.to_numpy()
    for k, d in enumerate(dts):
        hist = v[1: k + 1] if variant == "incl" else v[1:k]
        hist = hist[~np.isnan(hist)]
        if len(hist) < 250:
            lab[d] = "не определён"
            continue
        q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
        x = v[k]
        lab[d] = "низкий" if x <= q1 else ("средний" if x <= q2 else "высокий")
    return pd.Series(lab)


txt = (C.TAB / "TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")
seg = txt[txt.index("**В9**"):txt.index("**В10**")]
parts = re.split(r"\nh = (\d+); строк: ", seg)[1:]
for variant in ("incl",):
    R = regimes(variant)
    tot = bad = 0
    for h, body in zip(parts[0::2], parts[1::2]):
        h = int(h)
        cnt = {k: int(v) for k, v in re.findall(r"(низкий|средний|высокий|не определён) (\d+)", body.splitlines()[0])}
        fcs = {m: C.restrict(frames[h][m], C.common_keys(list(frames[h].values()))) for m in MOD}
        ref = fcs["HAR-J"]
        lab = ref.date.map(R)
        mine_cnt = lab.value_counts().to_dict()
        ok_cnt = all(mine_cnt.get(k, 0) == v for k, v in cnt.items())
        print(f"[{variant}] h={h}: строк по режимам в файле {cnt}; мои {mine_cnt}; совпали: {ok_cnt}")
        for ln in body.splitlines():
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(c) == 4 and c[0] in MOD:
                m = c[0]
                f = fcs[m]
                lb = f.date.map(R)
                for j, rg in enumerate(("низкий", "средний", "высокий")):
                    mine = f[lb == rg].groupby("ticker").q.mean().mean()
                    v = float(c[1 + j].replace(",", "."))
                    tot += 1
                    if abs(v - round(mine, 4)) > 1e-9:
                        bad += 1
                        print("  РАСХ", h, m, rg, v, round(mine, 4))
    print(f"[{variant}] ячеек {tot}, расхождений {bad}")
pickle.dump(regimes("incl"), open(H / "y4b_regimes.pkl", "wb"))
