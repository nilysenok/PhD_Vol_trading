"""Т-005, Л28: команды круга 8 для `cel.py` — `--run krug8` (новые точки семейств BA…BF на разработке ≤ 30.12.2021, дозапись в реестр (строки 1–893 не меняются), ряды названных и 10 лучших по K_t,
CEL_KRUG8.md), пересборка документа (`--doc`), проверка реестра круга 8 (`--check`). Ворота не открываются; бары позже 30.12.2021 не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd6 as C6  # noqa: E402
import cel_cmd7 as C7  # noqa: E402
import cel_doc8 as DOC8  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_wrt as W  # noqa: E402


def cmd_run8():
    df0 = R.read_reestr(last_krug=None) if R.REESTR.exists() else None
    d17, d8 = R8.split8(df0) if df0 is not None else (None, None)
    if d17 is None or len(d17) != R8.N_BEFORE or "wr_t" not in df0 or "dd_port" not in df0:
        raise SystemExit(f"--run krug8: нужен реестр кругов 1–7 ({R8.N_BEFORE} точек) со столбцами dd_port и wr_t")
    if len(d8):
        raise SystemExit(f"{R.REESTR}: круг 8 уже записан ({len(d8)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    df8 = R8.run_krug8(mk, rate, df0)
    R8.append_reestr8(df8)
    df = R.read_reestr(last_krug=None)
    save_series8(mk, df)
    DOC8.DOC8.write_text(DOC8.build(df), encoding="utf-8")
    nm, _ = DOC8.select8(df, DOC8.opened8())
    print(f"посчитано {len(df8)} точек круга 8; допущено {int(df8['admitted'].sum())}; названо: {nm}")


def save_series8(mk, df):
    """Ряды названных точек и 10 лучших по K_t на стратегию (кругов 1–8); существующие ряды не пересчитываются. Точки кругов 3–8 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    nm, _ = DOC8.select8(df, DOC8.opened8())
    names = {n for pair in nm.values() for n in pair} | {n for s in ("S3", "S4") for n in DOC8.ranked(df, s).head(10)["name"]}
    pts, old_mk, cache = G8.all_by_name8(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R8.wides8(mk, pts[n], None, cache)
        else:
            old_mk = old_mk or C6.old_market([pts[x] for x in names])
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_reestr8(df17, d8):
    """Круг 8: имена и порядок — как в сетке (новые точки), номера подряд после круга 7, K и K_t по соседям решётки семейства, мера, mera_t, допуск, семейство, база, веса, стороны, dd_port задан."""
    pts = G8.krug8()
    if list(d8["name"]) != [p.name for p in pts] or list(d8["num"]) != list(range(len(df17) + 1, len(df17) + len(d8) + 1)):
        return ["реестр круга 8: имена или номера не равны сетке круга 8"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df17["name"], df17[key])), **dict(zip(d8["name"], d8[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G8.neighbours_names(n)]) / (1 + len(G8.neighbours_names(n))) for n in d8["name"]}
        if max(abs(d8[col] - d8["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 8: {col} не совпадает с пересчётом по соседям")
    if max(abs(d8["mera"] - d8[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 8: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d8["mera_t"] - d8[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 8: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d8["lag_wr_t"] - d8.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 8: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d8["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d8.itertuples()]:
        bad.append("реестр круга 8: допуск не совпадает с пересчётом")
    if [list(d8[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 8: семейство, база или веса не совпадают с сеткой")
    if d8["dd_port"].isna().any() or set(d8["sides"]) != {"L"} or (d8["krug"] != 8).any():
        bad.append("реестр круга 8: dd_port не задан у всех точек, стороны не «L» или круг не 8")
    return bad


def check_doc8(df):
    if not DOC8.DOC8.exists():
        return ["CEL_KRUG8.md нет"]
    return [] if DOC8.DOC8.read_text(encoding="utf-8") == DOC8.build(df) else ["CEL_KRUG8.md не совпадает с пересборкой из реестра"]


def doc8_if_run(df_all, d8):
    """Пересобрать документ круга 8, если круг посчитан (для `--doc`): ряды (существующие не пересчитываются) и текст."""
    if not len(d8):
        return None
    mk, _ = C7.market7()
    save_series8(mk, df_all)
    DOC8.DOC8.write_text(DOC8.build(df_all), encoding="utf-8")
    return "CEL_KRUG8.md пересобран"
