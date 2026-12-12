"""Т-004, Л25: команды круга 7 для `cel.py` — `--run krug7` (70 точек на разработке ≤ 30.12.2021, дозапись в реестр (строки 1–823 не меняются), ряды названных и 10 лучших по K_t,
`cel/vol_krug7.json`, CEL_KRUG7.md), пересборка документа (`--doc`), проверка реестра круга 7 и файла волатильности (`--check`). Ворота не открываются; бары позже 30.12.2021 не читаются."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd6 as C6  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_doc7 as DOC7  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_wrt as W  # noqa: E402

N_BEFORE = 823                       # строки реестра кругов 1–6 (не меняются)


def market7():
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    return D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate), rate


def cmd_run7():
    df0 = R.read_reestr() if R.REESTR.exists() else None
    d16, d7 = R7.split7(df0) if df0 is not None else (None, None)
    if d16 is None or len(d16) != N_BEFORE or "wr_t" not in df0 or "dd_port" not in df0:
        raise SystemExit(f"--run krug7: нужен реестр кругов 1–6 ({N_BEFORE} точек) со столбцами dd_port и wr_t")
    if len(d7):
        raise SystemExit(f"{R.REESTR}: круг 7 уже записан ({len(d7)} точек); реестр только дополняется")
    mk, rate = market7()
    df7, vol = R7.run_krug7(mk, rate, df0)
    R7.append_reestr7(df7)
    R7.VOL7.write_text(json.dumps(vol, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr()
    save_series7(mk, df)
    fill_vol(mk, df, vol)
    R7.VOL7.write_text(json.dumps(vol, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    DOC7.DOC7.write_text(DOC7.build(df), encoding="utf-8")
    print(f"посчитано {len(df7)} точек круга 7; допущено {int(df7['admitted'].sum())}; названо: {DOC7.named7(df, DOC7.opened7())}")


def fill_vol(mk, df, vol):
    """Волатильность портфеля для точек из таблиц документа (названные и 15 лучших по K_t на стратегию) — по сохранённому ряду, иначе пересчётом точки кругов 3–7; точки кругов 1–2 без ряда — не заполняются."""
    names = {n for pair in DOC7.named7(df, DOC7.opened7()).values() for n in pair} | {n for s in ("S3", "S4") for n in DOC7.ranked(df, s).head(15)["name"]}
    pts, cache = G7.all_by_name7(), {}
    for n in sorted(names - set(vol)):
        if (R.CEL / n / "daily.parquet").exists():
            vol[n] = R7.port_vol(R.load_series(R.CEL / n / "daily.parquet")[0])
        elif isinstance(pts[n], G3.P3):
            vol[n] = R7.port_vol(R7.wides7(mk, pts[n], None, cache)[0])


def save_series7(mk, df):
    """Ряды названных точек и 10 лучших по K_t на стратегию (кругов 1–7); существующие ряды не пересчитываются. Точки кругов 3–7 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    named = {n for pair in DOC7.named7(df, DOC7.opened7()).values() for n in pair}
    names = named | {n for s in ("S3", "S4") for n in DOC7.ranked(df, s).head(10)["name"]}
    pts, old_mk, cache = G7.all_by_name7(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R7.wides7(mk, pts[n], None, cache)
        else:
            old_mk = old_mk or C6.old_market([pts[x] for x in names])
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_reestr7(df16, d7):
    """Круг 7: имена и порядок — как в сетке (70), номера подряд после круга 6, K и K_t по соседям решётки круга 7, мера, mera_t, допуск, семейство, база, веса, стороны, dd_port задан."""
    pts = G7.krug7()
    if list(d7["name"]) != [p.name for p in pts] or list(d7["num"]) != list(range(len(df16) + 1, len(df16) + len(d7) + 1)):
        return ["реестр круга 7: имена или номера не равны сетке круга 7"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df16["name"], df16[key])), **dict(zip(d7["name"], d7[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G7.neighbours_names(n)]) / (1 + len(G7.neighbours_names(n))) for n in d7["name"]}
        if max(abs(d7[col] - d7["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 7: {col} не совпадает с пересчётом по соседям")
    if max(abs(d7["mera"] - d7[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 7: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d7["mera_t"] - d7[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 7: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d7["lag_wr_t"] - d7.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 7: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d7["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d7.itertuples()]:
        bad.append("реестр круга 7: допуск не совпадает с пересчётом")
    if [list(d7[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 7: семейство, база или веса не совпадают с сеткой")
    if d7["dd_port"].isna().any() or list(d7["sides"]) != ["LS" if p.shorts else "L" for p in pts]:
        bad.append("реестр круга 7: dd_port не задан у всех точек или стороны не совпадают с сеткой")
    return bad


def check_vol7(d7):
    """Файл волатильности: есть у каждой точки круга 7 и её основ; у точек с сохранённым рядом — равен пересчёту по ряду."""
    if not R7.VOL7.exists():
        return ["cel/vol_krug7.json нет"]
    vol = json.loads(R7.VOL7.read_text(encoding="utf-8"))
    bad = [f"vol_krug7.json: нет значения для {n}" for n in R7.baseline_names(G7.krug7()) + list(d7["name"]) if n not in vol]
    for n, v in vol.items():
        if (R.CEL / n / "daily.parquet").exists():
            wc, _ = R.load_series(R.CEL / n / "daily.parquet")
            if abs(R7.port_vol(wc) - v) > 1e-6:
                bad.append(f"vol_krug7.json: {n}: {R7.port_vol(wc)} != {v}")
    return bad


def check_doc7(df):
    if not DOC7.DOC7.exists():
        return ["CEL_KRUG7.md нет"]
    return [] if DOC7.DOC7.read_text(encoding="utf-8") == DOC7.build(df) else ["CEL_KRUG7.md не совпадает с пересборкой из реестра"]


def doc7_if_run(df_all, d7):
    """Пересобрать документ круга 7, если круг посчитан (для `--doc`): ряды (существующие не пересчитываются) и текст."""
    if not len(d7):
        return None
    mk, _ = market7()
    save_series7(mk, df_all)
    vol = json.loads(R7.VOL7.read_text(encoding="utf-8"))
    fill_vol(mk, df_all, vol)                                                    # уже записанные значения не меняются; дописываются недостающие (точки таблиц)
    R7.VOL7.write_text(json.dumps(vol, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    DOC7.DOC7.write_text(DOC7.build(df_all), encoding="utf-8")
    return "CEL_KRUG7.md пересобран"
