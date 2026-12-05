"""В17-H5T: гейты GATES.md (`r8.py --check-*`). Каждая проверка печатает одну строку и возвращает 0 (ok) или 1. G5 — `r8leak.py`."""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd

import r8feat as FT
import r8lib as L8
from r2lib import K
from r8leak import leak

# запрещённые ряды и каталоги; каталог баров `bars_10m_full/` (хранилище баров M10, строки begin < 2021-12-31) — не ряд «full» и разрешён
FORBID = re.compile(r"_add_|\.full\.|_full_|_full\.|/vorota/|/itog/|ITOG_YEARS|ITOG_SUMMARY|/srav/|fwd|OTL|PROTOKOL_OTLOZH|ZHURNAL|/proverka/|\.env")
CARD_NEED = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей", "## Критерий успеха",
             "## Критерий остановки", "## Число обучений", "## Проверки утечек", "## Пометка о full")
TRAIN_NEED = ("## Состав входов", "## Ожидание", "## Критерий", "## Число обучений")
COND = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)"]
TS = re.compile(r"по `date`: (\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d)")


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%d.%m.%Y %H:%M:%S")


def _out(ok: bool, msg: str) -> int:
    print(msg + (": ok" if ok else ": НЕТ"))
    return 0 if ok else 1


def _fmt(v: float) -> str:
    return f"{v:+.3f}".replace(".", ",").replace("-", "−")


def _diff(a: pd.DataFrame, b: pd.DataFrame, cols: list) -> float:
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"), validate="one_to_one")
    out = 0.0
    for c in cols:
        x, y = m[c + "_a"].to_numpy(float), m[c + "_b"].to_numpy(float)
        if (np.isnan(x) != np.isnan(y)).any():
            return float("inf")
        f = ~np.isnan(x)
        out = max(out, float(np.abs(x[f] - y[f]).max()) if f.any() else 0.0)
    return out


def check(a: str, M) -> int:  # noqa: C901 — одна развилка на гейт
    O = M.OUT
    if a == "--check-order":
        r = M.run_info()
        t_plan = _t(TS.search(M.PLAN.read_text()).group(1))
        t_cards = max(_t(TS.search(p.read_text()).group(1)) for p in M.layer_cards())
        ok = (t_plan < _t(r["первый --diag"]) and t_cards < _t(r["первый --layers"]) and r["sha256 PORYADOK.md"] == M.sha(M.PLAN)
              and r["sha256 карточек до счёта"] == M.cards_sha() and _t(r["первый --diag"]) < t_cards)
        return _out(ok, f"время плана {t_plan} < первый --diag {r['первый --diag']} < карточки {t_cards} < первый --layers {r['первый --layers']}; "
                        f"sha256 PORYADOK = записанному при --diag; sha256 карточек (до «Факт») = записанному при --layers")
    if a == "--check-reads":
        R = pd.read_csv(O / "READS.csv")["path"].tolist()
        allowed = {str(K.FEATURES_DISS)} | {str(K.DEV).format(s=s) for s in K.SEEDS} | {str(K.T19).format(s=s) for s in K.SEEDS} | \
                  {str(FT.BARS).format(t=t) for t in FT.TICKERS}
        bad = [p for p in R if p not in allowed or FORBID.search(p)]
        return _out(not bad, f"чтений {len(R)}, все в списке разрешённых: {'да' if not bad else bad}; запрещённых — {sum(bool(FORBID.search(p)) for p in R)}")
    if a == "--check-diag":
        T, Q = pd.read_csv(O / "PRIZNAKI.csv"), pd.read_csv(O / "KVINTILI.csv")
        n_plan = len(re.findall(r"^\| \d+ \| \w+ \|", M.PLAN.read_text(), flags=re.M))
        need = [f"наклон {y}" for y in range(2017, 2022)] + ["доля худших в Q5", "доля худших в Q1", "доля худших в Q5 (вне 2020-02…04)",
                                                              "p", "p Холм (13)", "лет со знаком общего"]
        ok = len(T) == n_plan == len(FT.NAMES) and T[need].notna().all().all() and len(Q) == 5 * len(T) and Q.notna().all().all()
        return _out(ok, f"признаков {len(T)} = в PORYADOK {n_plan}; у каждого 5 лет, 5 квинтилей ({len(Q)} строк), доли худших (все / вне 2020-02…04), p и p Холма")
    if a == "--check-t19":
        S8, T = pd.read_csv(O / "SLOI.csv"), pd.read_csv(O / "T19.csv")
        acc = set(S8.loc[S8["вердикт"] == "принята", "слой"])
        ok = set(T["слой"]) == acc and (len(T) == 0 or T["параметры строк 2019 постоянны"].all())
        return _out(ok, f"тест 2019: принятых {len(acc)}, посчитан у {len(T)} ({sorted(T['слой'])}); у непринятых нет; параметры строк 2019 постоянны")
    if a == "--check-mtlr":
        P, r = pd.read_csv(O / "MTLR_DEK2019.csv"), M.run_info()
        ok = len(P) == 5 and all(c in P.columns for c in FT.NAMES) and _t(r["первый --mtlr"]) > max(_t(r["первый вердикт"]), _t(r["первый --t19"]))
        return _out(ok, f"MTLR_DEK2019.csv: {len(P)} дат × {sum(c in P.columns for c in FT.NAMES)} признаков; первый --mtlr {r['первый --mtlr']} > "
                        f"вердикт {r['первый вердикт']} и --t19 {r['первый --t19']}")
    if a == "--check-cards":
        S8 = pd.read_csv(O / "SLOI.csv").set_index("слой")
        cards = M.layer_cards()
        miss, lack = [], []
        for p in cards:
            txt = p.read_text()
            miss += [(p.name, n) for n in CARD_NEED if n not in txt.split(M.FACT)[0]]
            if M.FACT not in txt or _fmt(S8.loc[p.stem, "эффект dev, %"]) not in txt.split(M.FACT)[1]:
                lack.append(p.name)
        tr = sorted(O.parent.glob("H5-5*.md"))
        tmiss = [(p.name, n) for p in tr for n in TRAIN_NEED if n not in p.read_text()]
        ok = len(cards) == len(S8) and not miss and not lack and len(tr) >= 1 and not tmiss and M.run_info()["sha256 карточек до счёта"] == M.cards_sha()
        return _out(ok, f"карточек слоёв {len(cards)} = слоёв {len(S8)}; разделы: {'есть' if not miss else miss}; числа эффекта в «Факт»: "
                        f"{'найдены' if not lack else lack}; карточек на обучение {len(tr)}, разделы: {'есть' if not tmiss else tmiss}; текст до «Факт» не менялся")
    if a == "--check-leak":
        return leak(M)
    if a == "--check-feat-pit":
        full = FT.build()
        cols = [c for c in full.columns if c not in ("date", "ticker")]
        res = {}
        for X in (pd.Timestamp("2017-06-30"), pd.Timestamp("2019-12-27"), pd.Timestamp("2020-03-16")):
            cutb = FT.build(cut=X)
            res[f"реальный {X.date()}"] = _diff(full[full["date"] <= X], cutb[cutb["date"] <= X], cols)
        fullm = FT.build(lead=1)
        for X in (pd.Timestamp("2019-12-27"), pd.Timestamp("2020-03-16")):
            cm = FT.build(cut=X, lead=1)
            res[f"мутант +1 день {X.date()}"] = _diff(fullm[fullm["date"] <= X], cm[cm["date"] <= X], cols)
        ok = all(v == 0.0 for k, v in res.items() if k.startswith("реальный")) and all(v > 0 for k, v in res.items() if k.startswith("мутант"))
        return _out(ok, f"столбцов {len(cols)} (сырые, z, z̃, контроли); " + "; ".join(f"{k}: max |Δ| {v:.2e}" for k, v in res.items()))
    D = M.load()
    if a == "--check-base":
        b = M.base_line(D)
        return 0 if M.print_base(b) else 1
    if a == "--check-guard":
        mx = max(pd.to_datetime(f["tp"]).max() for f in D["B"])
        try:
            L8.run([D["B"][0].tail(200).assign(tp=pd.Timestamp("2022-01-03"))], "tick")
            caught = False
        except K.Leak:
            caught = True
        zmax = D["Z"]["date"].max()
        bmax = max(FT.bar_days(t)["date"].max() for t in FT.TICKERS)
        ok = caught and mx <= K.CUT and zmax <= K.CUT and bmax <= K.CUT
        return _out(ok, f"отказ на строке t⁺ > 2021-12-31: {'да' if caught else 'нет'}; max t⁺ dev {mx.date()}; max дата панели {zmax.date()}, баров {bmax.date()} ≤ 2021-12-31")
    if a == "--check-layers":
        S8, KC = pd.read_csv(O / "SLOI.csv"), pd.read_csv(O / "KONTROLI.csv")
        sp = M.layer_specs()
        ok1 = (len(S8) == len(sp) == len(M.layer_cards()) and S8[COND].isin(["да", "нет"]).all().all() and S8["вердикт"].notna().all()
               and (KC.groupby("слой").size() == 2).all() and set(KC["слой"]) == set(S8["слой"]) and S8["дрейф уровня даты"].max() <= 1e-12)
        keep, L8.MIN_DATES = L8.MIN_DATES, 10 ** 9
        w0 = max(float(np.abs(g["G"].to_numpy() - g["F"].to_numpy()).max()) for lid, kind, cols, _ in sp for g in M._run(D["B"], kind, cols)[0])
        L8.MIN_DATES = keep
        ok = ok1 and w0 == 0.0
        return _out(ok, f"слоёв {len(S8)} = по правилу {len(sp)} = карточек {len(M.layer_cards())}; у каждого (i)…(vii), 2 контроля, вердикт; "
                        f"вложение (поправка выключена) max |G − F| {w0:.1e}; дрейф даты {S8['дрейф уровня даты'].max():.1e} ≤ 1e-12")
    print("ключи: --check-base|-order|-guard|-reads|-feat-pit|-leak|-diag|-layers|-t19|-mtlr|-cards")
    return 2
