"""Таблицы и отчёт `H1A_DEV.md` из результата `report.build`. Файлы пишутся один раз: иное содержимое при повторе — отказ."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard, metrics, shift

NAMES = {"VOL": "+ объём (H1-1)", "RNG": "+ диапазон (H1-2)", "BOTH": "+ оба (H1-3)", "H1-5": "ансамбль F2f × TR (H1-5)"}
COND = (("a", "(а) величина"), ("b", "(б) годы"), ("v", "(в) бумаги"), ("g", "(г) зёрна"), ("d", "(д) DM"), ("e", "(е) контроль"), ("zh", "(ж) лучше одиночной"))


def mark(v) -> str:
    return "—" if v is None else ("да" if v else "нет")


def verdict(r: dict) -> str:
    c, cfg = r["cond"], r["cfg"]
    thr = metrics.THR_TERM
    fail = [n for k, n in COND if c.get(k) is False]
    if cfg == "RNG":  # контроль (е) для диапазона в задании не запрашивался
        return f"отклонена: не выполнено {', '.join(fail)}" if fail else "(а)–(д) выполнены; (е) не считан (в задании нет) — итог не вынесен"
    if cfg == "H1-5":
        return "(а)–(д) выполнены; условие «эффект на цепочке ≥ 0,3 %» — лист Б" if not fail else f"не берётся: не выполнено {', '.join(fail)}"
    if fail:
        return f"отклонена: не выполнено {', '.join(fail)}"
    gate = r["gain"] >= metrics.THR_GATE
    return f"принята как слагаемое (порог {thr} %)" + ("; ворота цепочки 1,5 % открыты" if cfg == "BOTH" and gate else "")


def row(r: dict) -> dict:
    d = {"cfg": r["cfg"], "m17_dev": r["m17"], "m17_base": r["m17_base"], "gain_pct": r["gain"]}
    d.update({f"gain_{y}_pct": g for y, g in zip(guard.YEARS, r["year_gain"])})
    d.update(years_better_of5=r["years_better"], worst_year_pct=r["worst_year"], tickers_better_of17=r["tickers_better"])
    d.update({f"gain_seed{s}_pct": g for s, g in r["seed_gain"].items()})
    d.update(p_dm=r["p_dm"], p_ctrl=r["p_ctrl"], **{f"cond_{k}": c for k, c in r["cond"].items()}, verdict=verdict(r))
    return d


def tables(res: dict) -> pd.DataFrame:
    return pd.DataFrame([row(r) for r in list(res["rows"].values()) + [res["ens"]]])


def ctrl_table(res: dict) -> pd.DataFrame:
    rows = []
    for g in ("VOL", "BOTH"):
        c = res["rows"][g]["ctrl"]
        rows += [{"group": g, "realization": k, "lag": c["lags"][k], "gain_pct": c["gains"][k], "real_gain_seed42_pct": c["real42"]} for k in range(shift.N_REAL)]
    return pd.DataFrame(rows)


def md(res: dict, meta: dict, journal: str) -> str:
    ck, rows, ens = res["check"], res["rows"], res["ens"]
    L = ["# H1A_DEV — h1: объём и диапазон дня (В2-H1A), только dev", "",
         f"Статус: разработка, dev 2017–2021 (дата цели t⁺ ≤ 2021-12-30); full не считался и не читался. Код {meta['code'][:12]}, признаки {meta['features'][:12]}.", "",
         f"База: F2f своим проходом {ck['m17_mine']:.6f}; сохранённый F2f {ck['m17_saved']:.6f}; |разность с 0,278139| = {ck['diff_to_task']:.2e}; max |Δ ln f| = {ck['max_dln_f']:.1e}; G3: {'да' if ck['ok'] else 'НЕТ'}.", "",
         "М17 dev (QLIKE, шкала О; среднее по 17 бумагам), эффект к базе, %:", "",
         "| | без диапазона | с диапазоном |", "|---|---|---|",
         f"| без объёма | {rows['VOL']['m17_base']:.6f} (база) | {rows['RNG']['m17']:.6f}: {rows['RNG']['gain']:+.2f} % |",
         f"| с объёмом | {rows['VOL']['m17']:.6f}: {rows['VOL']['gain']:+.2f} % | {rows['BOTH']['m17']:.6f}: {rows['BOTH']['gain']:+.2f} % |", "",
         "| конфигурация | М17 dev | эффект % | годы 2017/18/19/20/21, % | лет из 5 (худший %) | бумаг из 17 | по зёрнам 42/43/44, % | p DM | p контроля |", "|---|---|---|---|---|---|---|---|---|"]
    for r in list(rows.values()) + [ens]:
        pc = "—" if r["p_ctrl"] is None else "%.3f" % r["p_ctrl"]
        yg = " / ".join("%+.2f" % g for g in r["year_gain"])
        sg = " / ".join("%+.2f" % r["seed_gain"][s] for s in sorted(r["seed_gain"]))
        L.append(f"| {NAMES[r['cfg']]} | {r['m17']:.6f} | {r['gain']:+.2f} | {yg} | {r['years_better']} ({r['worst_year']:+.2f}) | "
                 f"{r['tickers_better']} | {sg} | {r['p_dm']:.3f} | {pc} |")
    L += ["", "Вердикт по условиям (а)–(е), (ж) (пороги: слагаемое 0,5 %, ворота цепочки 1,5 %):", "",
          "| конфигурация | " + " | ".join(n for _, n in COND) + " | итог |", "|---|" + "---|" * (len(COND) + 1)]
    for r in list(rows.values()) + [ens]:
        L.append(f"| {NAMES[r['cfg']]} | " + " | ".join(mark(r["cond"].get(k)) for k, _ in COND) + f" | {verdict(r)} |")
    L += ["", f"«Оба» против лучшей из одиночных: {rows['BOTH']['gain_vs_best_single']:+.2f} % к лучшему М17 одиночной.", "",
          "Контроль (е): циклический сдвиг признаков внутри бумаги, 20 реализаций (лаг 252 и 19 случайных, seed 20261204), зерно 42; "
          "статистика — эффект ряда зерна 42 против базы зерна 42; p = (1 + #{контроль ≥ реальный}) / 21.", ""]
    for g in ("VOL", "BOTH"):
        c = rows[g]["ctrl"]
        L.append(f"- {NAMES[g]}: реальный эффект (зерно 42) {c['real42']:+.3f} %; контроль: min {min(c['gains']):+.3f}, медиана {sorted(c['gains'])[10]:+.3f}, max {max(c['gains']):+.3f} %; p = {rows[g]['p_ctrl']:.3f}.")
    L += ["", "H1-5: вес TR ½ назначен заранее; TR — ряд `T3c10.TR` dev с K1p той же функцией, что у базы; ряды выровнены по ключам; обучений нет.", "", "Журнал обучений:", "", journal]
    return "\n".join(L) + "\n"


def write_once(path: Path, text: str) -> None:
    guard.guard_path(path)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"{path}: иное содержимое, перезапись отказана")
    path.write_text(text)
