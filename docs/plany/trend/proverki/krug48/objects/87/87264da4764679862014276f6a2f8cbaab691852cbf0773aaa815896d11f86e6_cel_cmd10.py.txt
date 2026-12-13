"""Т-005, Л32: команды круга 10 для `cel.py` — `--run krug10` (точки семейств DA…DE на разработке ≤ 30.12.2021, дозапись в реестр (строки 1–1154 не меняются), ряды названных точек и их основ, CEL_KRUG10.md),
пересборка документа (`--doc`), проверка реестра круга 10 (`--check`). Ворота не открываются; бары и строки свода позже 30.12.2021 не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd6 as C6  # noqa: E402
import cel_cmd7 as C7  # noqa: E402
import cel_doc10 as DOC10  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run10 as R10  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_wrt as W  # noqa: E402


def cmd_run10():
    df0 = R.read_reestr(last_krug=10) if R.REESTR.exists() else None
    d9, d10 = R10.split10(df0) if df0 is not None else (None, None)
    if d9 is None or len(d9) != R10.N_BEFORE or "ret_k" not in df0:
        raise SystemExit(f"--run krug10: нужен реестр кругов 1–9 ({R10.N_BEFORE} точек) со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d10):
        raise SystemExit(f"{R.REESTR}: круг 10 уже записан ({len(d10)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df10 = R10.run_krug10(bundle, rate, df0)
    R9.append_reestr9(df10)
    df = R.read_reestr(last_krug=10)
    save_series10(bundle, df)
    DOC10.DOC10.write_text(DOC10.build(df), encoding="utf-8")
    nm, _, de = DOC10.select10(df, DOC10.opened10())
    print(f"посчитано {len(df10)} строк круга 10; допущено {int(df10['admitted'].sum())}; названо: {nm}; DE: {[(x['s4'], x['status']) for x in de]}")


def series_names(df):
    """Названные точки круга и их основы без дивидендов (ряды `cel/<имя>/daily.parquet`)."""
    nm, _, _ = DOC10.select10(df, DOC10.opened10())
    named, bases = DOC10.names_and_bases(nm, [], df)
    krug = dict(zip(df["name"], df["krug"]))
    return [n for n in named + bases if int(krug[n]) != 9]                       # точки круга 9 (до правки VTBR) — значения реестра как есть, ряд заново не считается


def save_series10(bundle, df):
    """Ряды названных точек и их основ (существующие не пересчитываются). Точки кругов 9–10 — `wides10`; точки кругов 3–8 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    names = series_names(df)
    pts, old_mk, cache = G10.all_by_name10(), None, {}
    for n in names:
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R10.wides10(bundle, pts[n], None, cache)
        else:
            old_mk = old_mk or C6.old_market([pts[x] for x in names])
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_reestr10(df9, d10):
    """Круг 10: имена и порядок — как в сетке, номера подряд после круга 9, K и K_t по соседям решётки (меры узлов кругов 1–9 — из реестра), мера, mera_t, допуск, семейство, база, веса, стороны, dd_port задан."""
    pts = G10.krug10()
    if list(d10["name"]) != [p.name for p in pts] or list(d10["num"]) != list(range(len(df9) + 1, len(df9) + len(d10) + 1)):
        return ["реестр круга 10: имена или номера не равны сетке круга 10"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df9["name"], df9[key])), **dict(zip(d10["name"], d10[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G10.neighbours_names(n)]) / (1 + len(G10.neighbours_names(n))) for n in d10["name"]}
        if max(abs(d10[col] - d10["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 10: {col} не совпадает с пересчётом по соседям")
    if max(abs(d10["mera"] - d10[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 10: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d10["mera_t"] - d10[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 10: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d10["lag_wr_t"] - d10.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 10: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d10["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d10.itertuples()]:
        bad.append("реестр круга 10: допуск не совпадает с пересчётом")
    if [list(d10[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 10: семейство, база или веса не совпадают с сеткой")
    if d10["dd_port"].isna().any() or list(d10["sides"]) != [R10.sides_of(p) for p in pts] or (d10["krug"] != 10).any():
        bad.append("реестр круга 10: dd_port не задан у всех точек, стороны не совпадают с сеткой или круг не 10")
    return bad


def check_doc10(df):
    if not DOC10.DOC10.exists():
        return ["CEL_KRUG10.md нет"]
    return [] if DOC10.DOC10.read_text(encoding="utf-8") == DOC10.build(df) else ["CEL_KRUG10.md не совпадает с пересборкой из реестра"]


def doc10_if_run(df_all, d10):
    """Пересобрать документ круга 10, если круг посчитан (для `--doc`): ряды названных (существующие не пересчитываются) и текст."""
    if not len(d10):
        return None
    if any(not (R.CEL / n / "daily.parquet").exists() for n in series_names(df_all)):
        mk, _ = C7.market7()
        save_series10(R9.Bundle(mk), df_all)
    DOC10.DOC10.write_text(DOC10.build(df_all), encoding="utf-8")
    return "CEL_KRUG10.md пересобран"


def doc10_all():
    """`--doc`: документ круга 10 из полного реестра (None — круг 10 не посчитан)."""
    df = R.read_reestr(last_krug=10)
    return doc10_if_run(df, R10.split10(df)[1])


def check10(df_all=None):
    """Все проверки круга 10 для `--check` (реестр и документ); нет строк круга 10 — пусто."""
    df_all = R.read_reestr(last_krug=10) if df_all is None else df_all
    df9, d10 = R10.split10(df_all)
    if not len(d10):
        return []
    bad = check_reestr10(df9, d10)
    return bad + (check_doc10(df_all) if not bad else [])
