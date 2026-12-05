"""Т-004, Л23: команды круга 5 для `cel.py` — `--run krug5` (62 точки на разработке ≤ 30.12.2021, дозапись в реестр, ряды названных и 10 лучших, `storona_krug5.json`, CEL_KRUG5.md),
пересборка рядов и документа (`--doc`), проверка реестра круга 5 (`--check`). Ворота не открываются."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_doc5 as DOC5  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid5 as G5  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_vorota as V  # noqa: E402

N_BEFORE = 650                       # строки реестра кругов 1–4 (не меняются)


def cmd_run5():
    """Круг 5: 62 точки на разработке, оба исполнения; дозапись в реестр (строки 1–650 не меняются), ряды, вклад сторон W, CEL_KRUG5.md."""
    df0 = R.read_reestr() if R.REESTR.exists() else None
    d14, d5 = R5.split5(df0) if df0 is not None else (None, None)
    if d14 is None or len(d14) != N_BEFORE or "dd_port" not in df0:
        raise SystemExit(f"--run krug5: нужен реестр кругов 1–4 ({N_BEFORE} точек) со столбцом dd_port")
    if len(d5):
        raise SystemExit(f"{R.REESTR}: круг 5 уже записан ({len(d5)} точек); реестр только дополняется")
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
    df5 = R5.run_krug5(mk, rate, df0)
    R5.append_reestr5(df5)
    df = R.read_reestr()
    save_series5(mk, df)
    DOC5.DOC5.write_text(DOC5.build(df), encoding="utf-8")
    print(f"посчитано {len(df5)} точек круга 5; допущено {int(df5['admitted'].sum())}; названо: {DOC5.named5(df, V.opened_pairs(5))}")


def save_series5(mk, df):
    """Ряды названных точек и 10 лучших на стратегию (кругов 1–5); существующие не пересчитываются. Точки кругов 3–5 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2.
    Вклад сторон W и доли медвежьего состояния — `storona_krug5.json` (если ещё нет)."""
    named = {n for pair in DOC5.named5(df, V.opened_pairs(5)).values() for n in pair}
    names = named | {n for s in ("S3", "S4") for n in DOC5.ranked(df, s).head(10)["name"]}
    pts, old_mk, cache = G5.all_by_name5(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R5.wides5(mk, pts[n], None, cache)
        else:
            if old_mk is None:
                d, h = D.read_bars("razrabotka")
                old_mk = D.build_market(d, h, D.read_imoex("razrabotka"), "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"),
                                        D.read_m10("razrabotka") if any(getattr(pts[x], "tf", "") == "M10" for x in names) else None)
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)
    if not DOC5.STORONA5.exists():
        DOC5.STORONA5.write_text(json.dumps(R5.sides_info(mk, cache), ensure_ascii=False, indent=1), encoding="utf-8")


def check_reestr5(df14, d5):
    """Круг 5: имена и порядок — как в сетке (62), номера подряд после круга 4, K по соседям (узлы U — точки круга 4), мера, допуск, семейство, база, веса, просадка портфеля задана."""
    pts = G5.krug5()
    if list(d5["name"]) != [p.name for p in pts] or list(d5["num"]) != list(range(len(df14) + 1, len(df14) + len(d5) + 1)):
        return ["реестр круга 5: имена или номера не равны сетке круга 5"]
    bad = []
    mera = {**dict(zip(df14["name"], df14["mera"])), **dict(zip(d5["name"], d5["mera"]))}
    k = {n: sum([mera[n]] + [mera[m] for m in G5.neighbours_names(n)]) / (1 + len(G5.neighbours_names(n))) for n in d5["name"]}
    if max(abs(d5["K"] - d5["name"].map(k))) > 1e-9:
        bad.append("реестр круга 5: K не совпадает с пересчётом по соседям")
    if max(abs(d5["mera"] - d5[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 5: мера не равна наибольшему из четырёх отставаний")
    if list(d5["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d5.itertuples()]:
        bad.append("реестр круга 5: допуск не совпадает с пересчётом")
    if [list(d5[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 5: семейство, база или веса не совпадают с сеткой")
    if d5["dd_port"].isna().any() or list(d5["sides"]) != ["LS" if p.shorts else "L" for p in pts]:
        bad.append("реестр круга 5: dd_port не задан у всех точек или стороны не совпадают с сеткой")
    return bad


def check_doc5(df):
    """Сообщения о расхождении CEL_KRUG5.md с пересборкой из реестра (df — круги 1–5)."""
    if not DOC5.DOC5.exists():
        return ["CEL_KRUG5.md нет"]
    return [] if DOC5.DOC5.read_text(encoding="utf-8") == DOC5.build(df) else ["CEL_KRUG5.md не совпадает с пересборкой из реестра"]


def doc5_if_run(df_all, d5):
    """Пересобрать документ круга 5, если круг посчитан (для `--doc`): ряды (существующие не пересчитываются) и текст."""
    if not len(d5):
        return None
    h, idx = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"))
    save_series5(mk, df_all)
    DOC5.DOC5.write_text(DOC5.build(df_all), encoding="utf-8")
    return "CEL_KRUG5.md пересобран"
