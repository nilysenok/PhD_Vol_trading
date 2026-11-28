"""Цикл 2 гибрида, h = 1 и 22: таблицы и отчёт `C2H_DEV.md` из сохранённых единиц `T4C2H<h>.unit_h<h>_C.pkl` и рядов full каналов (только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c2.hrep          # пишет таблицы и отчёт (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c2.hrep --check  # пересобирает в памяти и сверяет с файлами, ничего не пишет

F на full — цепочка принятых ступеней. Пока цепочка пуста, F ≡ B0: ряд F на full = ряд канала B0, нового расчёта нет. Непустая цепочка на full не считается
(карточка, разд. 2, ↺ 6): состояния ступеней и шкала С требуют баров M10 ≥ 2022, закрытых данных; строки F в таблицах full тогда нет, сравнения F — «не считалось».
N программы — на день регистрации (последняя строка `T4C2H<h>.*` реестра), не из живого реестра (класс № 178/215). Код h5 (`rep.py`) не затрагивается.
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr, stats
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.t4c2 import chan, hchan, hreg

DOC = chan.C2_DOC
GOAL, M_FAMILY, YEARS = {1: 0.300, 22: 0.700}, 9, WINDOWS["full"]
SUF = dict(ladder="R1", dev="DEV_TABLE", full="FULL", tick="FULL_TICK", stats="FULL_STATS")


def unit(h: int) -> dict:
    with open(chan.ROOT / f"data/regen/gl3v/T4/T4C2H{h}.unit_h{h}_C.pkl", "rb") as f:
        return pickle.load(f)


def n_registered(h: int) -> int:
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    own = set(hreg.ids(h))  # по перечню 25 id, а не по префиксу: поздние регистрации `T4C2H1.*.full` (Р4-H1) день регистрации не двигают (класс № 178/215)
    last = max(i for i, r in enumerate(rows) if r["id"] in own)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def full_losses(h: int) -> pd.DataFrame:
    """Таблица потерь full: H, X, L (среднее потерь по зёрнам; ряды full-файлов манифеста)."""
    fr, seeds = {}, {}
    for role in hchan.ROLES:
        e = hchan.SPEC[h][role]
        paths = [hchan.ROOT / p for p in hchan.files_of(h, role)["full"]]
        parts = []
        for p in paths:
            d = pd.read_parquet(p)
            if e[0] == "kal":
                cols = sorted(c for c in d.columns if c.startswith("f_s"))
                parts += [d[["date", "ticker", "rv"]].assign(f=d[c]) for c in cols]
            else:
                parts.append(d.rename(columns={e[5][0]: "rv", e[5][1]: "f"})[["date", "ticker", "rv", "f"]])
        seeds[role] = [f"{role}{i}" for i in range(len(parts))]
        for n, d in zip(seeds[role], parts):
            d = d.assign(date=pd.to_datetime(d["date"]))
            fr[n] = d[d["date"].dt.year >= 2017]
    L = evalq.align(fr)
    for r in hchan.ROLES:
        L[r] = L[seeds[r]].mean(axis=1)
    return L.drop(columns=[c for s in seeds.values() for c in s])


def check_fix(h: int, m: pd.Series) -> None:
    man = hchan.load_manifest(h)["channels"]
    for r in hchan.ROLES:
        if abs(round(float(m[r]), 4) - man[r]["fix_m17_full"]) > 1e-9:
            raise SystemExit(f"h{h} full {r}: {m[r]:.6f} не совпал с FIX_h{h}.json {man[r]['fix_m17_full']}")


def full_tables(h: int, L: pd.DataFrame, b0: str, chain: list) -> dict:
    ml, with_f = list("HXL"), not chain
    if with_f:
        L = L.assign(F=L[b0])
    names = (["F"] if with_f else []) + ml
    T, T22 = M17.per_ticker(L, names, YEARS), M17.per_ticker(L, names, [y for y in YEARS if y != 2022])
    m, m22 = M17.m17(T), M17.m17(T22)
    check_fix(h, m)
    yr, _ = M17.m17_by_year(L, names, YEARS)
    top = min(ml, key=lambda k: m[k])  # сильнейшая самостоятельная модель по М17 full
    full = [dict(series=n, m17_full=m[n], m17_no2022=m22[n], vs_goal_pct=100 * (m[n] / GOAL[h] - 1), vs_strongest_pct=100 * (m[n] / m[top] - 1),
                 strongest=top, **{f"y{y}": yr.loc[y, n] for y in yr.index}) for n in names]
    st = []
    for b in ml if with_f else []:
        d, d22 = T[b] - T["F"], T22[b] - T22["F"]
        dm = stats.dm(L, b, "F", h)["nw"]
        st.append(dict(base=b, strongest=b == top, n_better=int((d > TOL_EQ).sum()), n_worse=int((d < -TOL_EQ).sum()), n_eq=int((d.abs() <= TOL_EQ).sum()),
                       years_better=int((yr["F"] < yr[b]).sum()), n_years=len(yr), adv_pct=100 * (1 - m["F"] / m[b]), adv_no2022_pct=100 * (1 - m22["F"] / m22[b]),
                       n_better_no2022=int((d22 > TOL_EQ).sum()), n_worse_no2022=int((d22 < -TOL_EQ).sum()),
                       t_nw=dm["t"] if np.isfinite(dm["t"]) else 0.0, p1=dm["p1"] if np.isfinite(dm["p1"]) else 1.0))
    for r, a in zip(st, stats.holm([r["p1"] for r in st], M_FAMILY) if st else []):
        r.update(p_holm_m9=float(a), same_series=bool(np.array_equal(L["F"].to_numpy(), L[r["base"]].to_numpy())))
    tick = [dict(ticker=t, **{n: T.loc[t, n] for n in names}) for t in T.index]
    return dict(full=pd.DataFrame(full), tick=pd.DataFrame(tick), stats=pd.DataFrame(st))


def dev_tables(u: dict) -> dict:
    rows = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))} for r in u["rows"]])
    return dict(ladder=rows, dev=pd.DataFrame([dict(series=k, m17_dev=v["m17"], d1_dev=v["d1"]) for k, v in u["scores"].items()]))


def tables(h: int) -> dict:
    u = unit(h)
    return dict(h=h, unit=u, n_prog=n_registered(h), **dev_tables(u), **full_tables(h, full_losses(h), u["b0"], u["chain"]))


def _t(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"


def md_h(t: dict) -> list:
    h, u, fu, st = t["h"], t["unit"], t["full"], t["stats"]
    f = fu.set_index("series")
    c2, chain = u["c2"], u["chain"]
    base_dev = u["scores"]["B0"]["m17"]
    if chain:
        head = (f"**Итог.** Принята ступень: {'+'.join(chain)} над B0 = {u['b0']} (dev, шкала С): М17 dev {u['f_score']['m17']:.4f} против {base_dev:.4f} "
                f"({100 * (1 - u['f_score']['m17'] / base_dev):.2f} % лучше); контроль к2: p = {c2['p']:.3f}. **F на full не считается** (нужны бары M10 ≥ 2022 — закрытые данные, карточка разд. 2): "
                f"гибрид h{h} против цели {GOAL[h]:.3f} и против сильнейшей модели ({f.loc['H', 'strongest']}) по М17 full — «не считалось». Модели на full: "
                + ", ".join(f"{r} {f.loc[r, 'm17_full']:.4f}" for r in "HXL") + ".")
    else:
        head = (f"**Итог.** Принятых ступеней нет, F ≡ B0 = {u['b0']}: гибрид h{h} = {f.loc['F', 'm17_full']:.4f} на М17 full; цель {GOAL[h]:.3f} "
                f"{'достигнута' if f.loc['F', 'm17_full'] <= GOAL[h] else 'не достигнута'} ({f.loc['F', 'vs_goal_pct']:+.2f} %); против сильнейшей модели "
                f"({f.loc['F', 'strongest']}, {f.loc[f.loc['F', 'strongest'], 'm17_full']:.4f}) разницы нет (F ≡ B0).")
    txt = [f"## h = {h}", "", f"N программы на день регистрации: {t['n_prog']}. Карточка `C2H{h}_CARD.md`, каналы `CHANNELS_h{h}.json`. " + head, "",
           f"### {h}.1 Каналы и итог на dev (шкала С; B0 = {u['b0']}{'; выбор по D1 расходится' if u['b0_d1_differs'] else ''})", _t(t["dev"]), "",
           f"### {h}.2 Правило R1 по М17 dev", _t(t["ladder"][["slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst",
                                                              "tickers_better", "p_dm", "sign_diverge", "pass", "reason"]], 5), ""]
    if c2:
        txt += [f"Контроль к2 (19 блочных перестановок): М17 перестановок {min(c2['m17_perm']):.4f}…{max(c2['m17_perm']):.4f}, #≤F = {c2['n_le']}, p = {c2['p']:.3f}. "
                f"Абляции F (М17 dev, Δ % к F): " + "; ".join(f"без {a['dropped']}: {a['delta_pct']:+.2f}" for a in u["abl"]) + f". F_min: {'+'.join(u['f_min']) or '—'}.", ""]
    txt += [f"### {h}.3 Full: М17 (2017–2025), без 2022 и по годам", _t(fu), ""]
    if len(st):
        txt += [f"### {h}.4 F против каждой модели (DM Ньюи–Уэст, одностор.; Холм m = 9)", _t(st, 6), "",
                "F ≡ B0: строка B0 — тождество (p = 1), «лучше / хуже» — 0 / 0; остальные строки — модель B0 против других, не вклад гибрида.", ""]
    return txt + [f"### {h}.5 По бумагам (QLIKE full 2017–2025)", _t(t["tick"]), ""]


def outputs(ts: list) -> dict:
    out = {f"C2H{t['h']}_{SUF[k]}.csv": t[k].to_csv(index=False) for t in ts for k in SUF}
    body = ["# Гибрид (команда 4), цикл 2, h = 1 и 22: счёт dev по М17 и итог на full", "",
            "Статус: **исследовательский результат**; dev 2017–2021 (выбор ступеней), full 2017–2025 — чтение рядов каналов. Правило R1 — по М17 dev (↺ 1 карточки h5, толкование (34)). "
            "Все числа SBER — потолок.", ""]
    for t in ts:
        body += md_h(t)
    return {**out, "C2H_DEV.md": "\n".join(body) + "\n"}


def main(argv: list) -> None:
    out = outputs([tables(h) for h in hchan.HS])
    bad = []
    for n, s in out.items():
        p = DOC / n
        if "--check" in argv:
            if not p.exists() or p.read_text(encoding="utf-8") != s:
                bad.append(n)
        elif p.exists() and p.read_text(encoding="utf-8") != s:
            bad.append(n)
        elif not p.exists():
            p.write_text(s, encoding="utf-8")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
