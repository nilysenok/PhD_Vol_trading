"""Т-007, Л34: команды круга 11 для `cel.py` — `--run krug11` (семейства EA…EE на разработке ≤ 30.12.2021, дозапись в реестр (строки 1–1281 не меняются), ряды названных точек и их основ, `cel/vol_krug11.json`,
CEL_KRUG11.md), пересборка документа (`--doc`), проверка реестра круга 11 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_doc11 as DOC11  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run11 as R11  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402


def cmd_run11():
    df0 = R.read_reestr(last_krug=11) if R.REESTR.exists() else None
    d10, d11 = R11.split11(df0) if df0 is not None else (None, None)
    if d10 is None or len(d10) != R11.N_BEFORE or "ret_k" not in df0:
        raise SystemExit(f"--run krug11: нужен реестр кругов 1–10 ({R11.N_BEFORE} точек) со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d11):
        raise SystemExit(f"{R.REESTR}: круг 11 уже записан ({len(d11)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df11, vol = R11.run_krug11(bundle, rate, df0)
    R9.append_reestr9(df11)
    R11.VOL11.write_text(json.dumps(vol, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr(last_krug=11)
    save_series11(bundle, df)
    DOC11.DOC11.write_text(DOC11.build(df), encoding="utf-8")
    nm, _ = DOC11.select11(df, V.opened_pairs(11))
    print(f"посчитано {len(df11)} строк круга 11; допущено {int(df11['admitted'].sum())}; названо: {nm}")


def series_names(df):
    """Названные точки круга и их основы без дивидендов (ряды `cel/<имя>/daily.parquet`)."""
    nm, _ = DOC11.select11(df, V.opened_pairs(11))
    by = df.set_index("name", drop=False)
    named = sorted(nm.values())
    return named + sorted({by.loc[n, "base"] for n in named} - set(named))


def save_series11(bundle, df):
    """Ряды названных точек и их основ (существующие не пересчитываются)."""
    pts = G11.all_by_name11()
    for n in series_names(df):
        if not (R.CEL / n / "daily.parquet").exists():
            wc, wn = R11.wides11(bundle, pts[n])
            R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_reestr11(df10, d11):
    """Круг 11: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 11, волатильность задана."""
    pts = G11.krug11()
    if list(d11["name"]) != [p.name for p in pts] or list(d11["num"]) != list(range(len(df10) + 1, len(df10) + len(d11) + 1)):
        return ["реестр круга 11: имена или номера не равны сетке круга 11"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df10["name"], df10[key])), **dict(zip(d11["name"], d11[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G11.neighbours_names(n)]) / (1 + len(G11.neighbours_names(n))) for n in d11["name"]}
        if max(abs(d11[col] - d11["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 11: {col} не совпадает с пересчётом по соседям")
    if max(abs(d11["mera"] - d11[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 11: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d11["mera_t"] - d11[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 11: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d11["lag_wr_t"] - d11.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 11: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d11["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d11.itertuples()]:
        bad.append("реестр круга 11: допуск не совпадает с пересчётом")
    if [list(d11[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 11: семейство, база или веса не совпадают с сеткой")
    if d11["dd_port"].isna().any() or (d11["krug"] != 11).any() or (d11["strat"] != "S4").any():
        bad.append("реестр круга 11: dd_port не задан, круг не 11 или стратегия не S4")
    vol = DOC11.load_vol()
    if any(p.name not in vol for p in pts):
        bad.append("cel/vol_krug11.json: нет волатильности у части точек круга 11")
    return bad


def check_doc11(df):
    if not DOC11.DOC11.exists():
        return ["CEL_KRUG11.md нет"]
    return [] if DOC11.DOC11.read_text(encoding="utf-8") == DOC11.build(df) else ["CEL_KRUG11.md не совпадает с пересборкой из реестра"]


def doc11_all():
    """`--doc`: документ круга 11 из полного реестра (None — круг 11 не посчитан); недостающие ряды названных досчитываются."""
    df = R.read_reestr(last_krug=11)
    if not len(R11.split11(df)[1]):
        return None
    if any(not (R.CEL / n / "daily.parquet").exists() for n in series_names(df)):
        mk, _ = C7.market7()
        save_series11(R9.Bundle(mk), df)
    DOC11.DOC11.write_text(DOC11.build(df), encoding="utf-8")
    return "CEL_KRUG11.md пересобран"


def check11(df_all=None):
    """Все проверки круга 11 для `--check` (реестр и документ); нет строк круга 11 — пусто."""
    df_all = R.read_reestr(last_krug=11) if df_all is None else df_all
    df10, d11 = R11.split11(df_all)
    if not len(d11):
        return []
    bad = check_reestr11(df10, d11)
    return bad + (check_doc11(df_all) if not bad else [])
