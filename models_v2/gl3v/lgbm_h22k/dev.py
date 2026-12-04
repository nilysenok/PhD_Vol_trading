"""`--dev`: счёт ступеней на dev (t⁺ ≤ 2021-12-30; свод и бары < 2022-01-01) для H22-16 (K1 над S4), H22-18 (K1 над ансамблем) и H22-17 (слои без строк гэпа, затем K1).
Обучений нет. Пишет: ряды dev обоих кандидатов (`data/regen/gl3v_lgbm/h22k/`) и таблицы `DEV_STUPENI / DEV_KONTROLI / DEV_SOBYTIYA / DEV_SVERKA` в `docs/plany/lgbm/rezultat/H22K/`.
Критерии карточек не двигаются: вердикт по (а)–(д), контролям и знаку без дат цели 2020-02…04.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load, verdict as V
from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c.env import gmix
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22g import window as WG
from models_v2.gl3v.lgbm_h22k import devtab as T, events as EVT, layer, pipeline, weights
from models_v2.gl3v.lgbm_h22k import window as W
from models_v2.gl3v.t4c5 import events as EV4


def add_seed_series(root, o: dict, S4: dict) -> dict:
    """{метка: ряд}: F3, S4, ансамбль, их K1 и ряды по зёрнам (NOES → слои; ансамбль зерна — gmix(NOES, M22, ½) → слои, как `lgbm_h22c.ryady`)."""
    e, g2 = o["e"], o["k"]["g2"]
    D = e.D
    SS = {"F3": D["f3"].to_numpy(), "S4": S4["S4"], "ENS": o["S"]["ENS"]}
    for s in SEEDS:
        D[f"n{s}"] = load.geo(root, [load.T3 + f"T3c3.NOES.h22.s{s}.parquet"], D)
        SS[f"S4.{s}"] = e.layers4(e.s3(D[f"n{s}"].to_numpy()), True)
        SS[f"ENS.{s}"] = e.layers4(e.s3(gmix(D[f"n{s}"].to_numpy(), D[f"m{s}"].to_numpy(), WG.ENS_W)), True)
    for b in ("S4", "ENS"):
        for s in ("",) + tuple(f".{x}" for x in SEEDS):
            SS[f"{b}K1{s}"] = layer.apply(SS[f"{b}{s}"], g2)
    SS["F3K1"] = layer.apply(SS["F3"], g2)
    return SS


def h17_series(e, SS: dict, g2: np.ndarray) -> dict:
    """H22-17: S4 с параметрами по парам без строк гэпа (маска — g² строки, PIT), зёрна, контроль «вес 0 случайным парам (зерно 0)»; затем K1."""
    w = (g2 == 0).astype(float)
    rnd = np.ones(len(g2))
    rnd[np.random.default_rng(0).choice(len(g2), size=int((g2 > 0).sum()), replace=False)] = 0.0
    SS["S4w"], SS["S4r"] = weights.s4_weighted(e, SS["F3"], w), weights.s4_weighted(e, SS["F3"], rnd)
    for s in SEEDS:
        SS[f"S4w.{s}"] = weights.s4_weighted(e, e.D[f"n{s}"].to_numpy(), w)
    for nm in ("S4w", "S4r") + tuple(f"S4w.{s}" for s in SEEDS):
        head, dot, tail = nm.partition(".")
        SS[f"{head}K1{dot}{tail}"] = layer.apply(SS[nm], g2)
    return {"nest": float(np.abs(np.log(weights.s4_weighted(e, SS["F3"], np.ones(len(g2))) / SS["S4"])).max())}


def event_tables(o: dict, root, win) -> tuple:
    """Таблица событий: счётчики отбора, типы источника, лаг объявление → гэп; строки гэпа по календарю против панели."""
    k, D, cal = o["k"], o["e"].D, o["k"]["cal"]
    ev = k["ev"]
    in_frame = ev[pd.MultiIndex.from_frame(ev[["ticker", "gap"]]).isin(pd.MultiIndex.from_frame(D[["ticker", "tp"]]))]
    cls = EVT.source_classes(in_frame, k["src"], EVT.read_end(win))
    lag = np.searchsorted(cal, in_frame["gap"].to_numpy("datetime64[ns]")) - np.searchsorted(cal, in_frame["announce_pit"].to_numpy("datetime64[ns]"))
    rows = [{"показатель": n, "значение": v} for n, v in k["counts"].items()]
    rows += [{"показатель": "событий с датой гэпа ≤ 2021-12-30 (после отбора)", "значение": len(ev)}, {"показатель": "реестр вне календаря панели (гэпа нет)", "значение": k["no_gap"]},
             {"показатель": "событий, чей гэп — день цели строки кадра (по tp панели)", "значение": len(in_frame)}]
    rows += [{"показатель": f"источник: {c}", "значение": int((cls == c).sum())} for c in ("первичный", "неагрегатор", "только агрегаторы", "нет строки сверки")]
    rows += [{"показатель": "лаг объявление → гэп, сессий: минимум", "значение": int(lag.min())}, {"показатель": "лаг: медиана", "значение": float(np.median(lag))},
             {"показатель": "объявлено за ≥ 22 сессии до гэпа", "значение": int((lag >= 22).sum())}]
    return pd.DataFrame(rows), in_frame


def sverka_table(o: dict, SS: dict, nest: dict, bars_last: str, root) -> pd.DataFrame:
    """Сверка: строки гэпа по календарю и по tp панели, K1 над F3 против 0,50347 — на НАБОРЕ ДИАГНОСТИКИ (`godna_korr`, 117 строк, правило t4c5; `EVT.load_diag`), а не на строгом наборе слоя; вложение, границы чтения."""
    e, k = o["e"], o["k"]
    D, g2 = e.D, k["g2"]
    date, tk = D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy()
    tpp = D["tp"].to_numpy("datetime64[ns]")
    g2p = layer.g2_rows(date, tk, tpp, k["ev"], k["close"])
    g2t = layer.g2_rows(date, tk, tpp, EV4.with_gap(EVT.load_diag(root, W.DEV), k["cal"]), k["close"])  # набор диагностики + правило `t4c5` (реестр позже последней сессии — события нет)
    both, only_c, only_p = int(((g2 > 0) & (g2p > 0)).sum()), int(((g2 > 0) & ~(g2p > 0)).sum()), int((~(g2 > 0) & (g2p > 0)).sum())
    q_cal, q_pan, q_t4 = T.m17q(D, layer.apply(SS["F3"], g2)), T.m17q(D, layer.apply(SS["F3"], g2p)), T.m17q(D, layer.apply(SS["F3"], g2t))
    rows = [("строк в кадре dev", len(D)), ("строк гэпа: набор диагностики (godna_korr), правило t4c5 (с проверкой «реестр позже последней сессии»), tp панели — как диагностика (карточка: 117)", int((g2t > 0).sum())),
            ("строк гэпа: слой листа, tp панели бумаги", int((g2p > 0).sum())), ("строк гэпа: слой листа, календарь, видимый на d (используется)", int((g2 > 0).sum())),
            ("из них в обоих наборах (календарь ∩ tp панели)", both), ("только календарь", only_c), ("только tp панели", only_p), ("M17 dev F3", T.m17q(D, SS["F3"])),
            ("K1 над F3, набор диагностики, правило t4c5, tp панели", q_t4), ("K1 над F3, слой листа, tp панели", q_pan), ("K1 над F3, слой листа, календарь (используется)", q_cal),
            ("известное K1 над F3 (K1_DEV.md разд. 4)", W.K1_F3_DEV), ("|K1 над F3, набор диагностики − известное|", abs(q_t4 - W.K1_F3_DEV)), ("допуск", W.K1_F3_TOL),
            ("сверка K1 над F3 (набор диагностики, правило t4c5, tp панели) в допуске", "да" if abs(q_t4 - W.K1_F3_DEV) <= W.K1_F3_TOL else "НЕТ"),
            ("строк с датой цели по календарю: без даты (календарь не виден) / отличается от tp панели", f"{k['target_counts']['nat']} / {k['target_counts']['differs_from_panel']}"),
            ("max t⁺ кадра (панель)", str(D["tp"].max().date())), ("max дата d кадра", str(D["date"].max().date())), ("max реестр прочитанных событий свода", str(k["ev_all"]["record_date"].max().date())),
            ("строк свода с реестром ≥ 2022-01-01 прочитано", 0), ("последний бар прочитан", bars_last), ("вложение: S4 с весом 1 всем парам против S4, max |Δ ln F|", nest["nest"])]
    return pd.DataFrame(rows, columns=["показатель", "значение"])


def verdicts(D, SS: dict, k: dict) -> tuple:  # xtask: длинная — линейный перечень ступеней и контролей
    """(строки ступеней, строки контролей): H22-16, H22-18, H22-17 + справочные."""
    cal, close, tp, ev = k["cal"], k["close"], k["tp"], k["ev"]
    r16, m16 = T.stage_row(D, SS, "H22-16.S4K1", "H22-16 S4 + K1", "S4", "S4K1", T.seed_pairs("S4", "S4K1"))
    c16, ok16 = T.control_rows(D, SS, "S4", "S4K1", ev, cal, close, tp, m16["gain_pct"], "H22-16")
    r16["итог"], r16["причина"] = V.verdict(m16, ok16)
    r18, m18 = T.stage_row(D, SS, "H22-18.ENSK1", "H22-18 ансамбль + K1", "ENS", "ENSK1", T.seed_pairs("ENS", "ENSK1"))
    c18, ok18 = T.control_rows(D, SS, "ENS", "ENSK1", ev, cal, close, tp, m18["gain_pct"], "H22-18")
    pos = r18["эффект_без_t+_2020-02…04_%"] > 0
    r18["итог"], r18["причина"] = V.verdict(m18, ok18 and pos and r16["итог"], "" if pos else "; знак без 2020-02…04 не плюс")
    r18["причина"] += "" if r16["итог"] else "; H22-16 не принята — H22-18 по карточке не считается"
    rx, _ = T.stage_row(D, SS, "справочно", "H22-18 ансамбль + K1 к S4 + K1", "S4K1", "ENSK1", (), "справочно: преимущество ансамбля — один эпизод?")
    r17, m17 = T.stage_row(D, SS, "H22-17", "H22-17 слои без строк гэпа → K1", "S4K1", "S4wK1", T.seed_pairs("S4K1", "S4wK1"), "слагаемое к H22-16")
    ctl = V.metrics(D, SS, "S4K1", "S4rK1")["gain_pct"]
    bad = [n for n, v in (("зёрна", all(g > 0 for g in m17["seed_gains"])), ("лет ≥ 3", m17["years_better"] >= 3), ("худший год ≥ −1 %", m17["worst_year_pct"] >= -1.0), ("контроль < ½", ctl < V.HALF * m17["gain_pct"])) if not v]
    r17["итог"], r17["причина"] = (not bad), ("условия слагаемого выполнены" if not bad else "не выполнено: " + ", ".join(bad)) + f"; контроль «вес 0 случайным парам» {ctl:+.3f} %"
    ref = [T.stage_row(D, SS, "K1 над F3 (справочно)", "диагностика", "F3", "F3K1", (), "сверка с K1_DEV.md")[0]]
    rx["итог"], rx["причина"] = "—", "справочно"
    for r in (r16, r18, r17):
        r["итог"] = "принята" if r["итог"] else "нет"
    return [r16, r18, rx, r17] + ref, c16 + c18 + [{"контроль": "H22-17: вес 0 случайным парам (зерно 0) вместо пар гэпа", "эффект_%": ctl, "порог": f"< {V.HALF * m17['gain_pct']:.3f} %", "выполнено": "да" if ctl < V.HALF * m17["gain_pct"] else "нет"}]


def write_all(pathsd: dict, o: dict, SS: dict, st: pd.DataFrame, ctl: pd.DataFrame, evt: pd.DataFrame, sv: pd.DataFrame) -> None:
    any_p = next(iter(pathsd.values()))
    any_p.rez_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (("DEV_STUPENI", st), ("DEV_KONTROLI", ctl), ("DEV_SOBYTIYA", evt), ("DEV_SVERKA", sv)):
        df.to_csv(any_p.rez_dir / f"{name}.csv", index=False)
    D, g2 = o["e"].D, o["k"]["g2"]
    for name, p in pathsd.items():
        p.data_dir.mkdir(parents=True, exist_ok=True)
        f = SS["S4K1" if name == "H22-16.S4K1" else "ENSK1"]
        D[["date", "ticker", "rv"]].assign(f=f, g2=g2).to_parquet(p.dev_series, index=False)
        sm = {"candidate": name, "m17_dev": run.m17_of(D, f, run.YEARS_DEV), "gap_rows": int((g2 > 0).sum()), "series_sha256": hashlib.sha256(p.dev_series.read_bytes()).hexdigest(), "max_tp": str(D["tp"].max().date())}
        p.dev_summary.write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding="utf-8")


def main(root, pathsd: dict) -> int:
    ens = W.CANDS["H22-18.ENSK1"]
    log: list = []
    o = pipeline.build(root, W.DEV, ens, log)
    e, D, k = o["e"], o["e"].D, o["k"]
    if D["tp"].max() > W.CUT_DEV or D["date"].max() > W.CUT_DEV:
        raise SystemExit("отказ: строка с t⁺ или датой позже 31.12.2021")
    SS = add_seed_series(root, o, run.series_of(W.CANDS["H22-16.S4K1"].base, e))
    nest = h17_series(e, SS, k["g2"])
    srows, crows = verdicts(D, SS, k)
    evt, _ = event_tables(o, root, W.DEV)
    bars_last = max(r["последний_бар"] for r in log if "последний_бар" in r)
    sv = sverka_table(o, SS, nest, bars_last, root)
    st = pd.DataFrame(srows)
    write_all(pathsd, o, SS, st, pd.DataFrame(crows), evt, sv)
    for r in srows:
        print(f"{r['id']}: М17 dev {r['M17_dev']:.6f}, эффект {r['эффект_%']:+.3f} %, лет {r['лет_лучше']}, итог {r.get('итог', '—')}")
    return 0
