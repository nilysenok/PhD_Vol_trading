"""Л15, Л16 (Т-003): итог по лучшему из всех попыток реестра — устойчивость (Шарп по годам, «без бумаги» двумя способами, сдвиг параметров на шаг сетки, блочный бутстрап),
DSR с N = числу попыток, честная половина по всем попыткам. Число попыток и круги — из реестра и `chest_lib.circles()` (новый круг ничего здесь не меняет).
Счёт пишет csv в docs/plany/trend/chest/itog/ (честная половина — `podperiodyN.csv`, `chestnaya_polovinaN.csv`: файлы прежних N остаются);
текст CHEST_ITOG.md — chest_itog_doc.py из этих csv и реестра. Ничего не подбирается: лучший — по правилу карточки (наименьшая мера среди нумерованных).
Если лучший не сменился (имя и sha позиций совпали с манифестом), тяжёлые части (по годам, бутстрап, без бумаги, сдвиг) не пересчитываются — берутся прежние csv;
`--check` всё равно пересчитывает их и сверяет. Данные позже 27.02.2026 не читаются."""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_boot as CB  # noqa: E402
import chest_k2 as K2  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

DIR = CL.OUT / "itog"
HEAVY = ("po_godam.csv", "bootstrap.csv", "baza.csv", "bez_bumagi.csv", "sdvig.csv")      # не зависят от числа попыток: пересчёт только при смене лучшего


def pfile(n):
    return f"podperiody{n}.csv"


def hfile(n):
    return f"chestnaya_polovina{n}.csv"


def trials_frame(r=None):
    """Все попытки реестра: нумерованные варианты посчитанных кругов и строки «-zap» (попытки 37, 38); без строки «baza» (в реестре её нет).
    Должны быть посчитаны целиком все круги до последнего начатого (`chest_lib.n_expected`), имена не повторяются."""
    r = CL.read_reestr() if r is None else r
    n = CL.n_expected(r["name"])
    if n == 0 or len(r) != n or r["name"].duplicated().any():
        raise SystemExit(f"в реестре {len(r)} попыток, нужно {n} (сначала chest.py --run krugN)")
    return r


def best_of(r):
    return CL.best(r[~r["name"].str.endswith("-zap") & (r["num"] > 0)])


def port_series(pos):
    """Ряды портфеля ALL/EW (stage5c, ставка диссертации) по стратегиям: {S: (excess, total, net)}; net = Σw·net после комиссии 0,05 % (`AI.net_series`)."""
    kr = CL.kr_diss()
    _, ser = AI.run_cells(pos, kr, light=True)
    out = {}
    for s in CL.STRATS:
        c = ser[(s,) + K2.KEY]
        out[s] = (c["excess_ret"].to_numpy(float), c["total_ret"].to_numpy(float), AI.net_series(c, kr), c)
    return out


def sharpe_ret(ex, tot, net):
    """Избыточный Шарп портфеля (mean(excess)·√252 / std(total, ddof = 1)) и доходность (mean(net)·252·100, %/год)."""
    return float(ex.mean() * sqrt(252) / tot.std(ddof=1)), float(net.mean() * 252 * 100)


def port_stats(pos):
    return {s: sharpe_ret(*v[:3]) for s, v in port_series(pos).items()}


# ---------------------------------------------------------------- по годам, без бумаги (способ 1)
def by_year(pos):
    kr = CL.kr_diss()
    rows = []
    for s, v in port_series(pos).items():
        for x in AI.portfolio_by_year(v[3], kr).itertuples():
            rows.append({"strategy": s, "year": x.year, "n_sessions": x.n_sessions, "sharpe_excess": x.sharpe_excess, "sharpe_trading": x.sharpe_trading_net})
    return pd.DataFrame(rows)


def without_rows(pos, excluded, way):
    st = port_stats(pos)
    return [{"excluded": excluded, "way": way, "strategy": s, "sharpe_excess": v[0], "ret": v[1], "n_tickers": pos["ticker"].nunique()} for s, v in st.items()]


def without_a(pos, tickers=AS.TICKERS):
    """Способ 1: бумага исключена только из портфеля (позиции остальных бумаг те же)."""
    rows = []
    for t in tickers:
        rows += without_rows(pos[pos["ticker"] != t], t, "портфель")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- бутстрап, DSR, честная половина
def bootstrap(pos):
    rows = []
    for s, (ex, tot, net, _) in port_series(pos).items():
        sh, rt = CB.boot_stats(ex, tot, net)
        sr, rr = sharpe_ret(ex, tot, net)
        rows.append({"strategy": s, "T": len(ex), "sharpe": sr, "ret": rr, "target": CL.PRINTED[s]["sharpe"], "seed": CB.SEED, "block": CB.BLOCK,
                     **CB.summarize(sh, rt, CL.PRINTED[s]["sharpe"])})
    return pd.DataFrame(rows)


def dsr_rows(r, b, pos):
    """DSR избыточного Шарпа портфеля лучшего; N = число попыток реестра (len(r)), дисперсия — по Шарпам всех попыток той же стратегии (формула — `chest_k2.dsr`)."""
    out = []
    for s, (ex, tot, _, _) in port_series(pos).items():
        trials = r[f"{s}_sharpe"].to_numpy(float)
        sr = float(ex.mean() * sqrt(252) / tot.std(ddof=1))
        sk, ku = K2.moments(ex)
        d, sr0 = K2.dsr(sr, trials, len(ex), sk, ku, n_trials=len(trials))
        out.append({"strategy": s, "name": b["name"], "sharpe_series": sr, "sharpe_reestr": float(b[f"{s}_sharpe"]), "T": len(ex), "skew": sk, "kurt": ku,
                    "N": len(trials), "var_trials_annual": float(np.var(trials, ddof=1)), "sr0_annual": sr0, "dsr": d,
                    "trials_min": float(trials.min()), "trials_max": float(trials.max())})
    return pd.DataFrame(out)


def half_rows(r):
    """Мера на каждом подпериоде (2022–2023, 2024–2025) для каждой попытки реестра — тот же расчёт, что в круге 2 (`chest_k2.sub_indicators`)."""
    allc, rows = CL.all_cfgs(), []
    for x in r.itertuples():
        pos = CL.read_pos(CL.OUT / x.name / CR.OUTS[0])
        for h, yrs in K2.HALVES.items():
            v = K2.sub_indicators(pos, yrs)
            rows.append({"name": x.name, "num": x.num, "half": h, **{f"{s}_{k}": v[(s, k)] for s in CL.STRATS for k in CL.IND},
                         "mera_pct": CL.mera(CL.deviations(v)), "free": CL.free_decisions(allc[x.name])})
        print(x.name, "подпериоды посчитаны", flush=True)
    return pd.DataFrame(rows)


def honest_rows(sp):
    """Честная половина по всем попыткам: выбор по мере на одном подпериоде → показатели на другом (и наоборот)."""
    h1, h2 = list(K2.HALVES)
    free = dict(sp.drop_duplicates("name").set_index("name")["free"])
    out = []
    for a, b in ((h1, h2), (h2, h1)):
        ma, mb = (dict(sp[sp["half"] == h].set_index("name")["mera_pct"]) for h in (a, b))
        n, m_a, m_b, rank_b = K2.honest_half(ma, mb, free)
        row = sp[(sp["half"] == b) & (sp["name"] == n)].iloc[0]
        out.append({"choose_on": a, "evaluate_on": b, "name": n, "mera_choose": m_a, "mera_eval": m_b, "rank_on_eval": rank_b, "n_trials": len(mb),
                    "best_on_eval": min(mb, key=mb.get), "mera_best_on_eval": min(mb.values()), **{f"{s}_{k}": row[f"{s}_{k}"] for s in CL.STRATS for k in CL.IND}})
    return pd.DataFrame(out)


def baza_row():
    """Напечатанное, воспроизведённое кодом диссертации (a_sprav/baza: выбор с годом Y в обучении): показатели тем же расчётом, что варианты."""
    v, ref = CL.indicators(CL.read_pos(AS.OUT / "baza" / "daily_positions.parquet"))
    return pd.DataFrame([{"strategy": s, "sharpe": v[(s, "sharpe")], "ret": v[(s, "ret")], "sharpe_fact": ref[s]} for s in CL.STRATS])


# ---------------------------------------------------------------- движковые части: сдвиг параметров, «без бумаги» способ 2
def engine_parts(cfg, pos, workers):
    """Сдвиг параметров сигнала на шаг и «без бумаги» со вторым способом — только для вариантов, где есть выбранные наборы (не LIT, не VSE, не собранные)."""
    import chest_sel as CS
    import chest_stab as ST
    import perezapusk_lib as PL
    if cfg.lit or cfg.vse or cfg.derived:
        return pd.DataFrame(), pd.DataFrame(), False
    swf, v4 = PL.load_modules(CS.code_dir())
    chosen = ST.restore(CL.OUT / cfg.name / CR.OUTS[1], swf, v4)
    pool = CR.make_pool(workers)
    try:
        if not ST.positions_from(pool, cfg, chosen, AS.TICKERS).equals(pos):
            raise SystemExit("наборы params.csv, восстановленные из сеток кода, не воспроизводят позиции варианта")
        sh = _shift_rows(pool, cfg, pos, chosen, swf, ST)
        wb = _without_b(pool, cfg, pos, ST) if cfg.common else pd.DataFrame()
    finally:
        pool.close()
        pool.join()
    return sh, wb, True


def _scenario_row(pos, new, sid, extra):
    merged = pd.concat([pos[pos["strategy"] != sid], new]).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)
    v, ref = CL.indicators(merged)
    return {**extra, **{f"{s}_{k}": v[(s, k)] for s in CL.STRATS for k in CL.IND}, "mera_pct": CL.mera(CL.deviations(v)),
            "S3_sharpe_fact": ref["S3"], "S4_sharpe_fact": ref["S4"]}


def _shift_rows(pool, cfg, pos, chosen, swf, ST):
    rows = []
    for sid, p, vals, step in ST.scenarios(swf):
        ch, moved, total = ST.shifted(chosen, sid, vals, p, step)
        new = ST.positions_from(pool, cfg, ch, AS.TICKERS)
        rows.append(_scenario_row(pos, new, sid, {"scenario": f"{sid}: {p} {step:+d} шаг", "strategy": sid, "param": p, "step": step,
                                                  "moved": moved, "total": total}))
        print("сдвиг", sid, p, step, f"сдвинуто {moved} из {total}", f"мера {rows[-1]['mera_pct']:.1f}", flush=True)
    return pd.DataFrame(rows)


def _without_b(pool, cfg, pos, ST):
    st = ST.selection_state(pool, cfg, AS.TICKERS)
    if not ST.positions_without_selection(pool, cfg, st, None).equals(pos):
        raise SystemExit("повторный выбор общих наборов по всем 17 бумагам не воспроизводит позиции варианта")
    rows = []
    for t in AS.TICKERS:
        rows += without_rows(ST.positions_without_selection(pool, cfg, st, t), t, "портфель и отбор")
        print("без бумаги (отбор)", t, flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- запуск, проверка
def best_unchanged(b):
    """Лучший тот же (имя и sha позиций совпали с манифестом итога) и прежние csv тяжёлых частей на месте — их пересчёт не нужен."""
    mf = DIR / "manifest.json"
    if not mf.exists() or not all((DIR / f).exists() for f in HEAVY):
        return None
    man = json.loads(mf.read_text())
    same = man["best"] == b["name"] and man["sha256_positions"] == CR.sha(CL.OUT / b["name"] / CR.OUTS[0])
    return man if same else None


def run(workers):
    r = trials_frame()
    b = best_of(r)
    cfg = CL.all_cfgs()[b["name"]]
    pos = CL.read_pos(CL.OUT / b["name"] / CR.OUTS[0])
    DIR.mkdir(parents=True, exist_ok=True)
    man = best_unchanged(b)
    if man is None:
        by_year(pos).to_csv(DIR / "po_godam.csv", index=False)
        bootstrap(pos).to_csv(DIR / "bootstrap.csv", index=False)
        baza_row().to_csv(DIR / "baza.csv", index=False)
        wa = without_a(pos)
        sh, wb, ok = engine_parts(cfg, pos, workers)
        pd.concat([wa, wb]).to_csv(DIR / "bez_bumagi.csv", index=False)
        sh.to_csv(DIR / "sdvig.csv", index=False)
    else:
        ok = man["engine_parts"]
        print(f"лучший не сменился ({b['name']}, sha позиций совпал): по годам, бутстрап, без бумаги, сдвиг — прежние csv; считаются DSR и честная половина", flush=True)
    dsr_rows(r, b, pos).to_csv(DIR / "dsr.csv", index=False)
    import chest_expo as XP                                                       # Л17: таблица «экспозиция и ставка» (база, R-040, лучший) — каждый раз, она дёшева
    import chest_ogov as OG                                                       # Л18: таблица экспозиции (с % годовых) и csv оговорок — тоже каждый раз
    OG.write(b["name"])
    sp = half_rows(r)
    sp.to_csv(DIR / pfile(len(r)), index=False)
    honest_rows(sp).to_csv(DIR / hfile(len(r)), index=False)
    man = {"best": b["name"], "num": int(b["num"]), "engine_parts": ok, "sha256_positions": CR.sha(CL.OUT / b["name"] / CR.OUTS[0]), "seed": CB.SEED, "block": CB.BLOCK,
           "repeats": CB.REPEATS, "n_trials": len(r)}
    (DIR / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return 0


def _same(a, b, tol=1e-9):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    return list(a.columns) == list(b.columns) and len(a) == len(b) and all(
        np.allclose(a[c], b[c], atol=tol, rtol=0) if a[c].dtype.kind == "f" else (a[c] == b[c]).all() for c in a.columns)


def check(bad):
    """Для --check: лучший по реестру совпал с манифестом итога, sha позиций, бутстрап / DSR / по годам / без бумаги (способ 1) пересчитаны и равны csv; честная
    половина равна выбору из podperiodyN.csv (N = число попыток реестра), а мера на подпериодах лучшего и первой попытки — пересчёту; n_trials манифеста равно N."""
    mf = DIR / "manifest.json"
    if not mf.exists():
        bad.append("itog: нет manifest.json (chest.py --itog)")
        return
    man = json.loads(mf.read_text())
    r = trials_frame()
    b = best_of(r)
    if man["best"] != b["name"] or man["sha256_positions"] != CR.sha(CL.OUT / b["name"] / CR.OUTS[0]):
        bad.append("itog: лучший или sha его позиций не совпал с манифестом итога")
        return
    pos = CL.read_pos(CL.OUT / b["name"] / CR.OUTS[0])
    for fn, new in (("po_godam.csv", by_year(pos)), ("bootstrap.csv", bootstrap(pos)), ("dsr.csv", dsr_rows(r, b, pos)), ("baza.csv", baza_row())):
        if not _same(pd.read_csv(DIR / fn, float_precision="round_trip"), new):
            bad.append(f"itog: {fn} != пересчёт")
    import chest_expo as XP
    if not (DIR / XP.FILE).exists() or not _same(pd.read_csv(DIR / XP.FILE, float_precision="round_trip"), XP.table(XP.variants(b["name"]))):
        bad.append(f"itog: {XP.FILE} != пересчёт (chest.py --itog)")
    import chest_ogov as OG
    OG.check(bad, b["name"])
    old = pd.read_csv(DIR / "bez_bumagi.csv", float_precision="round_trip")
    if not _same(old[old["way"] == "портфель"], without_a(pos)):
        bad.append("itog: bez_bumagi.csv (способ «портфель») != пересчёт")
    if man.get("n_trials") != len(r) or not (DIR / pfile(len(r))).exists() or not (DIR / hfile(len(r))).exists():
        bad.append(f"itog: манифест или csv итога не по {len(r)} попыткам реестра (chest.py --itog)")
        return
    sp = pd.read_csv(DIR / pfile(len(r)), float_precision="round_trip")
    if not _same(pd.read_csv(DIR / hfile(len(r)), float_precision="round_trip"), honest_rows(sp)):
        bad.append(f"itog: {hfile(len(r))} != выбор из {pfile(len(r))}")
    if sorted(sp["name"].unique()) != sorted(r["name"]):
        bad.append(f"itog: {pfile(len(r))} не по всем {len(r)} попыткам реестра")
    for x in (r[r["name"] == b["name"]].iloc[0], r.iloc[0]):
        p = CL.read_pos(CL.OUT / x["name"] / CR.OUTS[0])
        for h, yrs in K2.HALVES.items():
            m = CL.mera(CL.deviations(K2.sub_indicators(p, yrs)))
            if abs(m - float(sp[(sp["name"] == x["name"]) & (sp["half"] == h)]["mera_pct"].iloc[0])) > 1e-9:
                bad.append(f"itog: {pfile(len(r))}: {x['name']} {h}: мера != пересчёт")


if __name__ == "__main__":
    a = np.array([0.01, -0.02, 0.03, 0.0] * 50)
    assert sharpe_ret(a, a, a)[1] == a.mean() * 252 * 100
    print("OK")
