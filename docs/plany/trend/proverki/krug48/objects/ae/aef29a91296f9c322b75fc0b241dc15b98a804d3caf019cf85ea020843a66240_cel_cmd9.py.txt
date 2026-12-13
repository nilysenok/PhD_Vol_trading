"""Т-005, Л30: команды круга 9 для `cel.py` — `--run krug9` (104 точки семейств CA…CD на разработке ≤ 30.12.2021, дозапись в реестр (строки 1–1050 не меняются), ряды названных точек, выплаты и доли дней
с позицией, CEL_KRUG9.md), пересборка документа (`--doc`), проверка реестра круга 9 (`--check`). Ворота не открываются; бары и строки свода позже 30.12.2021 не читаются."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd6 as C6  # noqa: E402
import cel_cmd7 as C7  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_doc9 as DOC9  # noqa: E402
import cel_doc9b as DB  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_wrt as W  # noqa: E402


def cmd_run9():
    df0 = R.read_reestr(last_krug=9) if R.REESTR.exists() else None
    d8, d9 = R9.split9(df0) if df0 is not None else (None, None)
    if d8 is None or len(d8) != R9.N_BEFORE or "ret_k" not in df0:
        raise SystemExit(f"--run krug9: нужен реестр кругов 1–8 ({R9.N_BEFORE} точек) со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d9):
        raise SystemExit(f"{R.REESTR}: круг 9 уже записан ({len(d9)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df9, shares = R9.run_krug9(bundle, rate, df0)
    R9.append_reestr9(df9)
    DB.DAYSJSON.write_text(json.dumps(shares, ensure_ascii=False, indent=1), encoding="utf-8")
    DB.DIVJSON.write_text(json.dumps({"stats": DIV.stats(bundle.svod, bundle.ev, mk), "by_year": DIV.by_year(bundle.svod, bundle.ev, mk)}, ensure_ascii=False, indent=1), encoding="utf-8")
    df = R.read_reestr(last_krug=9)
    save_series9(bundle, df)
    DOC9.DOC9.write_text(DOC9.build(df), encoding="utf-8")
    nm, _ = DOC9.select9(df, DOC9.opened9())
    print(f"посчитано {len(df9)} точек круга 9; допущено {int(df9['admitted'].sum())}; названо: {nm}")


def save_series9(bundle, df):
    """Ряды названных точек (существующие не пересчитываются). Точки круга 9 — `wides9`; точки кругов 3–8 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    nm, _ = DOC9.select9(df, DOC9.opened9())
    names = {n for pair in nm.values() for n in pair}
    pts, old_mk, cache = G9.all_by_name9(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R9.wides9(bundle, pts[n], None, cache)
        else:
            old_mk = old_mk or C6.old_market([pts[x] for x in names])
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_reestr9(df8, d9):
    """Круг 9: имена и порядок — как в сетке (104), номера подряд после круга 8, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, стороны, dd_port задан."""
    pts = G9.krug9()
    if list(d9["name"]) != [p.name for p in pts] or list(d9["num"]) != list(range(len(df8) + 1, len(df8) + len(d9) + 1)):
        return ["реестр круга 9: имена или номера не равны сетке круга 9"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = dict(zip(d9["name"], d9[key]))
        k = {n: sum([m[n]] + [m[x] for x in G9.neighbours_names(n)]) / (1 + len(G9.neighbours_names(n))) for n in d9["name"]}
        if max(abs(d9[col] - d9["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 9: {col} не совпадает с пересчётом по соседям")
    if max(abs(d9["mera"] - d9[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 9: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d9["mera_t"] - d9[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 9: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d9["lag_wr_t"] - d9.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 9: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d9["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d9.itertuples()]:
        bad.append("реестр круга 9: допуск не совпадает с пересчётом")
    if [list(d9[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 9: семейство, база или веса не совпадают с сеткой")
    if d9["dd_port"].isna().any() or set(d9["sides"]) != {"L"} or (d9["krug"] != 9).any():
        bad.append("реестр круга 9: dd_port не задан у всех точек, стороны не «L» или круг не 9")
    return bad


def check_doc9(df):
    if not DOC9.DOC9.exists():
        return ["CEL_KRUG9.md нет"]
    return [] if DOC9.DOC9.read_text(encoding="utf-8") == DOC9.build(df) else ["CEL_KRUG9.md не совпадает с пересборкой из реестра"]


def doc9_if_run(df_all, d9):
    """Пересобрать документ круга 9, если круг посчитан (для `--doc`): ряды названных (существующие не пересчитываются) и текст."""
    if not len(d9):
        return None
    mk, _ = C7.market7()
    save_series9(R9.Bundle(mk), df_all)
    DOC9.DOC9.write_text(DOC9.build(df_all), encoding="utf-8")
    return "CEL_KRUG9.md пересобран"


def doc9_all():
    """`--doc`: документ круга 9 из полного реестра (None — круг 9 не посчитан)."""
    df = R.read_reestr(last_krug=9)
    return doc9_if_run(df, R9.split9(df)[1])


def check9(df_all=None):
    """Все проверки круга 9 для `--check` (реестр и документ); нет строк круга 9 — пусто."""
    df_all = R.read_reestr(last_krug=9) if df_all is None else df_all
    df8, d9 = R9.split9(df_all)
    if not len(d9):
        return []
    bad = check_reestr9(df8, d9)
    return bad + (check_doc9(df_all) if not bad else [])
