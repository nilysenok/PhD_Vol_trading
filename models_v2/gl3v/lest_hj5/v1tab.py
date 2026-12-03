"""LEST HJ5, Ж-348: таблица владельцу и выходы V1 — чистые функции от кадров рядов и строк обхода (обучения нет).
Потеря % = 100 · (М17 ступени / М17 базы − 1), база клетки — E2P6 + КЛ1; «хуже S1» — М17 бумаги (года) ступени больше М17 S1 на общих строках на допуск `TOL_EQ` проекта.
Число оценок — по определению карточки §2.1 п. 3: параметров × число переоценок (якорей) в окне; параметры включают свободные члены, σ̂² и параметр КЛ."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import TOL_EQ, WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.upr8 import evalr as E
from models_v2.gl3v.upr11 import spec as S11

from . import crit, spec as S, tab

STATUS = "разработка; критерий В1-Ж348 (отступление от В2 по Ж-348, после просмотра результатов лестницы); full (по дате прогноза) — только ворота; пороги устойчивости справочно; выборка 2026 не открывалась"
CRISIS22 = ("2022-02-01", "2022-04-30")  # окно добавлено дирижёром по слову «кризисам»; только на full
NA = "не считался"


def header(sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n"


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def pair_L(fr, ref, window: str) -> pd.DataFrame:
    L = core.pair_losses([fr], [ref], S.H, window)
    core.require_years(L, window)
    return L


def loss_by(L: pd.DataFrame, window: str) -> tuple:
    """(потеря всего %, {бумага: %}, {год: %}) ступени (a) против ссылки (b) на строках L."""
    ys = WINDOWS[window]
    tk, (yr, _) = m17.per_ticker(L, ["a", "b"], ys), m17.m17_by_year(L, ["a", "b"], ys)
    tot = m17.m17(tk)
    return crit.pct(tot["a"], tot["b"]), {t: crit.pct(tk.loc[t, "a"], tk.loc[t, "b"]) for t in tk.index}, {int(y): crit.pct(yr.loc[y, "a"], yr.loc[y, "b"]) for y in yr.index}


def worse_than(fr, ref, window: str) -> tuple:
    """(бумаг хуже, бумаг, лет хуже, лет): М17 ступени больше М17 ссылки на допуск TOL_EQ, общие строки."""
    L, ys = pair_L(fr, ref, window), WINDOWS[window]
    tk, (yr, _) = m17.per_ticker(L, ["a", "b"], ys), m17.m17_by_year(L, ["a", "b"], ys)
    return int(((tk["a"] - tk["b"]) > TOL_EQ).sum()), len(tk), int(((yr["a"] - yr["b"]) > TOL_EQ).sum()), len(yr)


def stab_cols(fr_dev, fr_full, base_dev, base_full) -> dict:
    """Справочные пороги устойчивости против базы клетки: потеря по годам, бумаги > 1,0 %, кризис 2020 (dev-строки) и 2022 (full)."""
    Ld = pair_L(fr_dev, base_dev, "dev")
    tot, tk, yr = loss_by(Ld, "dev")
    lo, hi = S.S8.CRISIS[S.GATE_WINDOW]
    c = {"потеря_dev_%": tot, "бумаг_потеря_>1%_dev": sum(v > S.LIM_PCT for v in tk.values()), "лет_потеря_>1%_dev": sum(v > S.LIM_PCT for v in yr.values()),
         "кризис_2020_%": E.window_loss(Ld, lo, hi), **{f"потеря_dev_{y}_%": v for y, v in yr.items()}}
    if fr_full is None:
        return c | {"кризис_2022_%": None, "бумаг_потеря_>1%_full": None, "лет_потеря_>1%_full": None}
    Lf = pair_L(fr_full, base_full, "full")
    totf, tkf, yrf = loss_by(Lf, "full")
    return c | {"потеря_full_%": totf, "бумаг_потеря_>1%_full": sum(v > S.LIM_PCT for v in tkf.values()), "лет_потеря_>1%_full": sum(v > S.LIM_PCT for v in yrf.values()),
                "кризис_2022_%": E.window_loss(Lf, *CRISIS22), **{f"потеря_full_{y}_%": v for y, v in yrf.items()}}


def counts(fr_dev, fr_full, s1_dev, s1_full) -> dict:
    d = worse_than(fr_dev, s1_dev, "dev")
    c = {"бумаг_хуже_S1_dev_из_17": d[0], "лет_хуже_S1_dev_из_5": d[2]}
    if fr_full is None or s1_full is None:
        return c | {"бумаг_хуже_S1_full_из_17": NA, "лет_хуже_S1_full_из_9": NA}
    f = worse_than(fr_full, s1_full, "full")
    return c | {"бумаг_хуже_S1_full_из_17": f[0], "лет_хуже_S1_full_из_9": f[2]}


def owner_row(role: str, st: S.Step, kl: str, fr: dict, base: dict, s1: dict) -> dict:
    """Строка таблицы владельцу: состав, параметры, число оценок, М17 dev и full, запас, сравнение с S1, справочные пороги. fr/base/s1 — {'dev': кадр, 'full': кадр | None}."""
    cfg = S.cfg_of(st.raw)
    cx, mem = S11.complexity(cfg, kl), S.members(cfg)
    m_dev, m_full = tab.m17_win(fr["dev"], "dev"), None if fr["full"] is None else tab.m17_win(fr["full"], "full")
    row = {"роль": role, "id": st.rid, "ступень": st.name, "d": "d" in mem, "w": "w" in mem, "m": "m" in mem, "J": "J" in mem, "параметров": cx["params"],
           "оценок_dev": cx["estimates"], "оценок_full": None if fr["full"] is None else cx["params"] * cx["reest_full"], "переоценка_раз_в_лет": cfg.k, "КЛ": kl,
           "М17_dev": m_dev, "М17_full": m_full, "запас_к_цели_%": crit.reserve_pct(m_full)}
    row |= counts(fr["dev"], fr["full"], s1["dev"], s1["full"]) if st.name != "S1" else {"бумаг_хуже_S1_dev_из_17": 0, "лет_хуже_S1_dev_из_5": 0, "бумаг_хуже_S1_full_из_17": 0, "лет_хуже_S1_full_из_9": 0}
    return row | stab_cols(fr["dev"], fr["full"], base["dev"], base["full"])


def table_frame(rows: list) -> pd.DataFrame:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = pd.DataFrame([{k: (NA if r.get(k) is None else r.get(k)) for k in cols} for r in rows], columns=cols)
    return out.apply(lambda c: c.map(lambda v: f6(v) if isinstance(v, float) else ("да" if v is True else "нет" if v is False else v)))


def obhod_frame(rows: list, chosen: str | None, prior_full: set) -> pd.DataFrame:
    """Все 24 ступени: допуск, М17 dev, М17 full (откуда) и ворота; ступени выше выбранной — «не считался»."""
    out = []
    for r in rows:
        gate = None if r["m17_full"] is None else bool(r["m17_full"] <= S.GATE)
        src = "" if r["m17_full"] is None else ("прежний расчёт В2" if r["name"] in prior_full else "досчитан V1 (регистрация до счёта)" if r["name"] != "S1" else "ряд UPR11 (R14), пересчёт = ряду")
        out.append({"№": r["n"], "ступень": r["name"], "id": r["id"], "допущена_HAR-J": "да" if r["admitted"] else "нет", "k": r["k"], "допущена_В1-Ж348": "да" if r["eligible"] else "нет",
                    "М17_dev": f6(r["m17_dev"]), "М17_full": f6(r["m17_full"]) if r["m17_full"] is not None else NA, "запас_к_цели_%": f6(crit.reserve_pct(r["m17_full"])),
                    "ворота_full": "да" if gate else "нет" if gate is False else NA, "источник_full": src, "выбрана": "да" if r["name"] == chosen else ""})
    return pd.DataFrame(out)


def ust_frame(items: list) -> pd.DataFrame:
    """Длинная таблица: потери против базы клетки по годам и бумагам; items — (id, окно, потери по годам, потери по бумагам)."""
    out = []
    for rid, w, yr, tk in items:
        out += [{"id": rid, "окно": w, "разрез": tag, "ключ": k, "потеря_против_базы_%": f6(v)} for tag, d in (("год", yr), ("бумага", tk)) for k, v in sorted(d.items())]
    return pd.DataFrame(out)


def md_table(df: pd.DataFrame) -> list:
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def rezultat_text(rows: list, chosen: str | None, tb: pd.DataFrame, sha: dict, ctrl: dict, reg: dict, notes: list) -> str:
    w = next((r for r in rows if r["name"] == chosen), None)
    first = (f"Выбрана по В1-Ж348: {w['id']} ({w['name']}), М17 full {w['m17_full']:.4f} (цель {S.TARGET}, ворота {S.GATE}, запас {crit.reserve_pct(w['m17_full']):.2f} %), М17 dev {w['m17_dev']:.4f}"
             if w else "Выбрана по В1-Ж348: НЕТ — ни одна допущенная ступень не прошла ворота")
    L = [first, "", f"Статус: {STATUS}.", "", "## Ступени ниже выбранной (допущенные В1-Ж348), ворота full", ""]
    for r in rows:
        if w and r["n"] >= w["n"]:
            break
        if r["eligible"]:
            L.append(f"- № {r['n']} {r['name']}: М17 full {r['m17_full']:.4f} — {'проходит' if r['m17_full'] <= S.GATE else 'не проходит'} ворота {S.GATE}; М17 dev {r['m17_dev']:.4f}")
        else:
            L.append(f"- № {r['n']} {r['name']}: не допущена (нет d, w, m или J, либо переоценка реже раза в два года) — full не нужен")
    L += ["", "## Таблица владельцу (проценты; «хуже S1» — на общих строках с S1)", ""] + md_table(tb)
    L += ["", "## Контроли", ""] + [f"- {k}: {v}" for k, v in ctrl.items()]
    L += ["", "## Отступления", ""] + [f"- {x}" for x in notes]
    L += ["", "## sha и реестр", "", f"- код {sha['code']}", f"- карточка {sha['card']}", f"- входы {sha['inputs']}",
          f"- реестр: пар (id, h) до {reg['before']}, после {reg['after']}; N программы {reg['n_before']} → {reg['n_after']}", ""]
    return "\n".join(L)


def manifest(sha: dict, ctrl: dict, reg: dict, chosen: str | None) -> str:
    return json.dumps({"status": STATUS, "sha": sha, "controls": ctrl, "registry": reg, "chosen": chosen, "gate": S.GATE, "target": S.TARGET}, indent=1, sort_keys=True, ensure_ascii=False)
