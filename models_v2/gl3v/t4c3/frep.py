"""Р4-T4C3: отчёт full `C3_FULL.md` и таблицы `C3_FULL*.csv` цикла 3 (шкала О, все ключи с датой и t⁺ ≤ 2025-12-31); вызывается из `rep.py`.

F на full — замороженная на dev цепочка принятых ступеней. Пока цепочка пуста, F ≡ B0: ряд F = ряд канала B0, новых пар и новых счётов нет (full только F и принятых — Ж-314 п. 9). Непустая цепочка
считается на full по `chain_run` после регистрации пар full (`reg.register_full`); без неё — отказ. Каналы — ряды full из манифестов `CHANNELS_h5/h22.json` (как есть, шкала О).
Числа FIX (`fix_m17_full`) считались на ключах целиком, включая строки с t⁺ 2026; здесь — строки с t⁺ ≤ 2025-12-31 (решение владельца Ж-314 п. 5), разница показана.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr, stats, wf
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.t4 import c1_data as D
from models_v2.gl3v.t4c2 import chan, m10full as MF
from models_v2.gl3v.t4c3 import chain as C, frame as FR, reg

GOAL, YEARS, MODELS = {5: 0.600, 22: 0.700}, WINDOWS["full"], ["H", "X", "L"]


def series_of(h: int, u: dict) -> tuple:
    """-> (кадр full, {H, X, L, B0, F} ln прогнозов). Непустая цепочка — после регистрации пар full."""
    fr = FR.full_frame(h)
    comp = FR.channels(fr)["geo"]
    ser = {"H": comp["H"], "X": comp["X"], "L": comp["L"], "B0": comp[u["b0"]]}
    if not u["chain"]:
        return fr, {**ser, "F": ser["B0"]}
    done = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg"}
    if any((i, str(h)) not in done for i in reg.full_ids(h, u["chain"])):
        raise chan.NotFrozen(f"пары full h{h} не зарегистрированы до расчёта")
    fr = FR.with_state(fr, MF.load())
    steps = list(wf.walk(fr, "full", freq="M"))
    return fr, {**ser, "F": C.chain_run(fr, steps, comp, u["b0"], u["chain"], fr["r"].to_numpy(float))}


def tables(h: int, u: dict) -> dict:
    fr, ser = series_of(h, u)
    L = evalq.align({k: D.series(fr, v) for k, v in ser.items()})
    names = list(ser)
    T, T22 = M17.per_ticker(L, names, YEARS), M17.per_ticker(L, names, [y for y in YEARS if y != 2022])
    m, m22, d1 = M17.m17(T), M17.m17(T22), evalq.d1(L, names, YEARS)
    yr, _ = M17.m17_by_year(L, names, YEARS)
    top = min(MODELS, key=lambda k: m[k])
    fix = json.loads((chan.ROOT / f"docs/otchety/gl3v/T4/C2/CHANNELS_h{h}.json").read_text(encoding="utf-8"))["channels"]
    main = pd.DataFrame([dict(series=n, m17_full=m[n], m17_no2022=m22[n], d1_full=d1[n], vs_goal_pct=100 * (m[n] / GOAL[h] - 1), vs_strongest_pct=100 * (m[n] / m[top] - 1),
                              strongest=top, fix_m17_full=fix[n]["fix_m17_full"] if n in fix else np.nan) for n in names])
    st = []
    for b in MODELS:
        same = bool(np.array_equal(L["F"].to_numpy(), L[b].to_numpy()))
        dm = stats.dm(L, b, "F", h)["nw"] if not same else {"t": 0.0, "p1": 1.0}
        d = T[b] - T["F"]
        st.append(dict(base=b, strongest=b == top, same_series=same, adv_pct=100 * (1 - m["F"] / m[b]), n_better=int((d > TOL_EQ).sum()), n_worse=int((d < -TOL_EQ).sum()),
                       years_better=int((yr["F"] < yr[b]).sum()), t_nw=float(dm["t"]), p1_nw=float(dm["p1"])))
    return dict(h=h, u=u, main=main, years=yr[names].reset_index().rename(columns={"index": "year"}), tick=T[names].reset_index(), stats=pd.DataFrame(st), n=len(fr))


def _t(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False)


def md_h(t: dict, n_prog: int) -> list:
    h, u, f = t["h"], t["u"], t["main"].set_index("series")
    top = f.loc["F", "strongest"]
    verdict = ("достигнута" if f.loc["F", "m17_full"] <= GOAL[h] else "не достигнута")
    sig = (f"Принята цепочка {'+'.join(u['chain'])}: достижение — по цели на full с проверками." if u["chain"] else f"резерв = {u['b0']} (толкование (47)): в таблицы достижения целей не входит.")
    return [f"## h = {h}", "",
            f"**Итог.** F {'= цепочка ' + '+'.join(u['chain']) if u['chain'] else '≡ B0 = ' + u['b0']}: М17 full шкалы О {f.loc['F', 'm17_full']:.4f}; цель {GOAL[h]:.3f} **{verdict}** "
            f"({f.loc['F', 'vs_goal_pct']:+.2f} %); сильнейшая самостоятельная модель — {top} ({f.loc[top, 'm17_full']:.4f}), F против неё {f.loc['F', 'vs_strongest_pct']:+.2f} %. {sig} "
            f"Новых пар full нет: ступени не приняты на dev, N не изменился ({n_prog} на день регистрации dev). Ключей: {t['n']}.", "",
            f"### {h}.1 М17 full (2017–2025), без 2022; `fix_m17_full` — числа FIX на ключах целиком", _t(t["main"]), "",
            f"### {h}.2 F против трёх моделей (DM Ньюи–Уэст, одностор., справочно; Холм и бутстрап — Р4-STAT)", _t(t["stats"], 5), "",
            f"### {h}.3 По годам (М17 года)", _t(t["years"]), "", f"### {h}.4 По бумагам (QLIKE 2017–2025)", _t(t["tick"]), ""]


def outputs(us: dict, n_prog: int) -> dict:
    ts = [tables(h, us[h]) for h in us]
    body = ["# Гибрид (команда 4), цикл 3, h = 5 и 22: итог на full, шкала О", "",
            "Статус: **исследовательский результат**; full 2017–2025 — одно открытие, только F и принятые ступени (толкование (47)); ряды каналов — full-файлы манифестов, строки с t⁺ 2026 не читаются. "
            "Все числа SBER и панели — не подтверждение.", ""]
    for t in ts:
        body += md_h(t, n_prog)
    return {"C3_FULL.md": "\n".join(body) + "\n",
            "C3_FULL.csv": pd.concat([t["main"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
            "C3_FULL_YEARS.csv": pd.concat([t["years"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
            "C3_FULL_TICK.csv": pd.concat([t["tick"].assign(h=t["h"]) for t in ts]).to_csv(index=False),
            "C3_FULL_STATS.csv": pd.concat([t["stats"].assign(h=t["h"]) for t in ts]).to_csv(index=False)}
