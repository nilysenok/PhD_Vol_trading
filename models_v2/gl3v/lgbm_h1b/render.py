"""Таблицы и `H1B_DEV.md` из результата `tables.build`. Файлы пишутся один раз: иное содержимое при повторе — отказ."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard, metrics
from models_v2.gl3v.lgbm_h1b import tables

COND = (("a", "(а) величина"), ("b", "(б) годы"), ("v", "(в) бумаги"), ("g", "(г) зёрна"), ("d", "(д) DM"), ("e", "(е) контроль"), ("add", "добавка ≥ 0,3 %"), ("zh", "(ж) 2020 ≥ −1,5 %"))
NAMES = {"BOTH": "+ оба", "BOTH+TR": "+ оба + TR", "VOL": "+ объём", "VOL+TR": "+ объём + TR", "RNG": "+ диапазон (контроль е)",
         "BOTH+H1-5": "H1-5: оба × TR", "VOL+H1-5": "H1-5: объём × TR"}


def mark(v) -> str:
    return "—" if v is None else ("да" if v else "нет")


def verdict(r: dict) -> str:
    c, cfg = r["cond"], r["cfg"]
    fail = [n for k, n in COND if c.get(k) is False]
    if cfg == "RNG":
        return "H1-2 принята: (а)–(е) выполнены" if not fail else f"H1-2 отклонена: не выполнено {', '.join(fail)}"
    if cfg in ("BOTH", "VOL"):
        return f"слагаемое принято; ворота 1,5 % {'открыты' if r['gain'] >= metrics.THR_GATE else 'не открыты'}" if not fail else f"отклонена: {', '.join(fail)}"
    what = "TR (H1-4)" if cfg.endswith("+TR") else "ансамбль (H1-5)"
    return f"{what} берётся" if not fail else f"{what} не берётся: не выполнено {', '.join(fail)}"


def ordered(res: dict) -> list:
    b = res["blocks"]
    return [b["BOTH"]["chain"], b["BOTH"]["tr"], b["VOL"]["chain"], b["VOL"]["tr"], res["rng"], b["BOTH"]["ens"], b["VOL"]["ens"]]


def row(r: dict) -> dict:
    d = {"cfg": NAMES[r["cfg"]], "m17_dev": r["m17"], "gain_f2f_pct": r["gain"], "gain_chain_pct": r.get("gain_chain")}
    d.update({f"gain_{y}_pct": g for y, g in zip(guard.YEARS, r["year_gain"])})
    d.update({f"gain_chain_{y}_pct": g for y, g in zip(guard.YEARS, r.get("year_gain_chain") or [None] * 5)})
    d.update(years_better_of5=r["years_better"], worst_year_pct=r["worst_year"], tickers_better_of17=r["tickers_better"])
    d.update({f"gain_seed{s}_pct": g for s, g in r["seed_gain"].items()})
    d.update(p_dm=r["p_dm"], p_ctrl=r["p_ctrl"], **{f"cond_{k}": c for k, c in r["cond"].items()})
    d.update(years_better_chain=r.get("years_better_chain"), worst_year_chain_pct=r.get("worst_year_chain"), tickers_better_chain=r.get("tickers_better_chain"),
             p_dm_chain=r.get("p_dm_chain"), calib=r.get("pick"), m17_k1p=r.get("m17_k1p"), gain_k1p_f2f_pct=r.get("gain_k1p"), verdict=verdict(r))
    return d


def table(res: dict) -> pd.DataFrame:
    return pd.DataFrame([row(r) for r in ordered(res)])


def ctrl_table(res: dict) -> pd.DataFrame:
    c = res["rng"]["ctrl"]
    return pd.DataFrame([{"realization": k, "lag": c["lags"][k], "gain_pct": c["gains"][k], "real_gain_seed42_pct": c["real42"]} for k in range(len(c["gains"]))])


def cal_table(res: dict) -> pd.DataFrame:
    """Правило (24) на собственном ряде TR-версии: М17 dev (среднее потерь зёрен, КЛ0 — исходный ряд), принята ли, выбрана ли."""
    rows = []
    for g in tables.CHAINS:
        for x in res["blocks"][g]["tr"]["cal_rows"]:
            rows.append({"chain": NAMES[g], "variant": x["variant"], "M17": x["M17"], "M17_KL0": x["M17_KL0"], "rel_pct": x["rel_pct"], "years_better": x["years_better"],
                         "dm_p1": x["dm_p1"], "accepted": x["accepted"], "selected": x["selected"]})
    return pd.DataFrame(rows)


def md_table(res: dict) -> list:
    L = ["| конфигурация | М17 dev | к F2f, % | к своей цепочке, % | лет из 5 (худший %) | бумаг из 17 | зёрна 42/43/44, % | p DM | p контроля (е) | вердикт |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in ordered(res):
        gc = "—" if r.get("gain_chain") is None else "%+.2f" % r["gain_chain"]
        pc = "—" if r["p_ctrl"] is None else "%.3f" % r["p_ctrl"]
        sg = " / ".join("%+.2f" % r["seed_gain"][s] for s in sorted(r["seed_gain"]))
        L.append(f"| {NAMES[r['cfg']]} | {r['m17']:.6f} | {r['gain']:+.2f} | {gc} | {r['years_better']} ({r['worst_year']:+.2f}) | {r['tickers_better']} | {sg} | {r['p_dm']:.3f} | {pc} | {verdict(r)} |")
    return L


def md_conditions(res: dict) -> list:
    L = ["| конфигурация | " + " | ".join(n for _, n in COND) + " |", "|---|" + "---|" * len(COND)]
    L += [f"| {NAMES[r['cfg']]} | " + " | ".join(mark(r["cond"].get(k)) for k, _ in COND) + " |" for r in ordered(res)]
    return L


def md_best(res: dict) -> list:
    L = ["| цепочка | лучшая по dev среди принятых | М17 dev | к F2f, % | ворота 1,5 % |", "|---|---|---|---|---|"]
    for g, name in tables.CHAINS.items():
        b = res["best"][g]
        L.append(f"| {name} | {b['name']} | {b['m17']:.6f} | {b['gain']:+.2f} | {'проходит' if b['gate'] else 'не проходит'} |")
    return L


def md(res: dict, meta: dict, journal: str) -> str:
    rp, rn = res["repro"], res["rng"]
    L = ["# H1B_DEV — h1: TR поверх цепочки (H1-4), H1-5 на цепочке, контроль (е) для диапазона (В3-H1B), только dev", "",
         f"Статус: разработка, dev 2017–2021 (t⁺ ≤ 2021-12-30); full не считался и не читался. Код {meta['code'][:12]}, признаки H1A {meta['features'][:12]}.", "",
         f"G3 — воспроизведение `T3c10.TR` без признаков: М17 dev (КЛ1, среднее потерь зёрен) {rp['m17_kl1']:.10f} против записи {rp['m17_saved_kl1']:.10f}, "
         f"|Δ| = {rp['diff']['KL1']:.1e}; выбор (24) = {rp['pick']}; max |Δ ln f| = {rp['max_dln_f']:.1e}, ES-прогноз {rp['max_dln_fes']:.1e}; {'сошлось' if rp['ok'] else 'НЕ СОШЛОСЬ'}.", "",
         f"База F2f dev: {res['m17_base']:.6f}. М17 dev (QLIKE, шкала О), эффект — геом. среднее трёх зёрен, плюс — лучше:", ""]
    L += md_table(res) + ["", "Условия (да/нет; (е) у TR-версий наследуется от цепочки, в схеме TR не считался; у H1-5 нет (е) и (ж)):", ""] + md_conditions(res)
    L += ["", "Итог по цепочкам (кандидаты на ворота full):", ""] + md_best(res)
    c = rn["ctrl"]
    L += ["", f"Контроль (е) «+ диапазон»: реальный эффект (зерно 42) {c['real42']:+.3f} %; контроль 20 реализаций: min {min(c['gains']):+.3f}, медиана {sorted(c['gains'])[10]:+.3f}, "
          f"max {max(c['gains']):+.3f} %; p = {rn['p_ctrl']:.3f}.", "",
          "Калибровка TR-версий — правило (24) на собственном ряде: " + "; ".join(f"{NAMES[k + '+TR']}: {res['blocks'][k]['tr']['pick']} (К1p: {res['blocks'][k]['tr']['gain_k1p']:+.2f} % к F2f)" for k in tables.CHAINS) + ".", "",
          "Журнал обучений:", "", journal]
    return "\n".join(L) + "\n"


def write_once(path: Path, text: str) -> None:
    guard.guard_path(path)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"{path}: иное содержимое, перезапись отказана")
    path.write_text(text)
