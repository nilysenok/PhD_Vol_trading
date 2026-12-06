"""Т-005/Т-006, Л33: команда `cel.py --itog2` — итог кругов 8–10 (`CEL_ITOG2.md`, `cel/itog2/gate_calc.json`, дозапись просмотров в `cel/ustoj_prosmotry.csv`) и проверка `--check` (пересборка из файлов, к барам
ворот не ходит). Лучший вариант — пара с наименьшей `mera_pair_k` ОСНОВНОГО периода (03.01.2022 … 03.02.2026) среди всех открытий (равенство — раньше); по 2022–2025 и по строке 2026 ничего не выбирается."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_itog2_calc as C2  # noqa: E402
import cel_itog2_doc as DOC1  # noqa: E402
import cel_itog2_doc2 as DOC2  # noqa: E402
import cel_itog2_doc3 as DOC3  # noqa: E402
import cel_itog2_gate as G2  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svodk as SVODK  # noqa: E402
import cel_vorota as V  # noqa: E402

ITOG2 = R.CEL / "itog2"
CACHE = ITOG2 / "gate_calc.json"
DOC_PATH = D.ROOT / "docs" / "plany" / "trend" / "CEL_ITOG2.md"
JOURNAL = G2.JOURNAL


N_OPEN_ITOG2 = 47       # итог Т-005 (`CEL_ITOG2.md`, Л33) — документ о открытиях 1–47 (круги 1–10); открытия 48+ (круг 11, Т-007) в итог не входят, их сводка — `CEL_SVOD.md`, итог — `CEL_ITOG3.md`
LAST_KRUG_ITOG2 = 10    # реестр точек для итога Т-005 — круги 1–10: точек круга 11 в нём нет (двойники `exd` и `dv` круга 11 открываются только в воротах)


def upto(d):
    """Срез словаря по номеру открытия (ключи — строки номеров): только открытия 1–`N_OPEN_ITOG2`."""
    return {k: v for k, v in d.items() if int(k) <= N_OPEN_ITOG2}


def by_num(krows):
    out = {}
    for r in krows:
        out.setdefault(r["num"], {})[r["period"]] = r
    return out


def inputs(vorota=None, root=None):
    """Файлы: открытия, три периода (`vorota_k.csv`), основы без дивидендов (`vorota_bd.csv`), реестр, лучшая пара (по основному периоду) и сохранённые ряды её точек и их основ."""
    vp = Path(V.VOROTA if vorota is None else vorota)
    root = Path(R.CEL / "vorota" if root is None else root)
    rows, kmap = V.read_rows(vp)[:N_OPEN_ITOG2], upto(SVODK.by_num(K.read_csv_rows(vp.parent / K.NAME)))
    num = C2.best_num(kmap)
    row = rows[num - 1]
    return {"rows": rows, "kmap": kmap, "bdmap": upto(by_num(BD.read_bd(vp.parent / BD.NAME))), "reestr": R.read_reestr(last_krug=LAST_KRUG_ITOG2), "num": num, "row": row, "root": root,
            "saved": L.load_pair(num, row, root), "base": {s: R.load_series(root / str(num) / f"{row[s.lower()].removesuffix('+exd')}.parquet") for s in C2.STRATS}}


def dv_name(row, strat):
    return row[strat.lower()].removesuffix("+exd") + "+dv"


def opened_dv(rows, name, strat):
    """Первое открытие, в котором точка `name` стоит на месте стратегии `strat` (иначе None)."""
    return next((r for r in rows if r[strat.lower()] == name), None)


def dv_values(inp, gc):
    """{S3|S4: {MAIN: {...}, P25: {...}, src}} — вариант `dv`: из открытий, если точка открывалась, иначе из просмотра (`gc['dv_views']`)."""
    out = {}
    for s in C2.STRATS:
        name, op = dv_name(inp["row"], s), None
        op = opened_dv(inp["rows"], name, s)
        if op is not None:
            kk = inp["kmap"][op["num"]]
            out[s] = {key: {k: float(kk[key][f"{s}_{k}"]) for k in ("sharpe", "ret_k", "mera_k", "dd", "wr_t")} for key in (C2.MAIN, C2.P25)} | {"src": f"из открытия {op['num']} (`{name}`)"}
        else:
            cp = gc["dv_views"][s]
            out[s] = {key: {k: cp[key]["c"][k] for k in ("sharpe", "ret_k", "mera_k", "dd", "wr_t")} for key in (C2.MAIN, C2.P25)} | {"src": f"просмотр на барах ворот (`{name}`)"}
    return out


def calc_gate(inp, now=None):
    """Единственное место чтения баров ворот: загрузка внутри `D.gate()`, счёт пары открытия и её сдвигов (`cel_itog2_gate`), вариант `dv`. Журнал уже содержит строки Л33, а кэша нет — отказ."""
    if [j for j in CALC.read_journal_all(JOURNAL) if j["param"].startswith(CALC.L33_TAG)]:
        raise SystemExit(f"{JOURNAL}: строки Л33 уже есть, а {CACHE} нет — повтор счёта на барах ворот запрещён (журнал только дополняется); разберись вручную")
    import chest_lib as CL
    kr = CL.kr_diss()
    with D.gate():
        mk = D3.load_market3("vorota")
        bundle = R9.Bundle(mk, "vorota")
    pts = {s: G10.all_by_name10()[inp["row"][s.lower()]] for s in C2.STRATS}
    gc = G2.run_gate(bundle, kr, pts, inp["saved"], JOURNAL, now)
    gc["dv_views"] = {}
    for s in C2.STRATS:
        name = dv_name(inp["row"], s)
        if opened_dv(inp["rows"], name, s) is None:
            gc["dv_views"][s], jr = G2.run_dv(bundle, kr, name, s, JOURNAL, now)
            gc["views"].append(jr)
    return gc


def corr_of(inp, kr, strat):
    """Медиана попарных корреляций дневных доходностей портфеля по разным открытым точкам стратегии (основной период): (медиана, число точек)."""
    seen, series = set(), []
    for r in inp["rows"]:
        name = r[strat.lower()]
        if name in seen:
            continue
        seen.add(name)
        wc = R.load_series(inp["root"] / r["num"] / f"{name}.parquet")[0]
        series.append(L.port_series(wc, M.rows_of(wc, *L.WIN), kr)["net"])
    return C2.median_corr(series)


def make_ctx(inp, gc, kr):
    """Всё для документа из файлов и счёта ворот (`gate_calc.json`); бары не читаются."""
    saved, rows = inp["saved"], inp["rows"]
    _, attempts = SV.attempts_table(inp["reestr"], len(rows))
    cnt, _ = SV.sign_rows(inp["reestr"], rows)
    ws = {s: saved[s][0] for s in C2.STRATS}
    return {**inp, "gc": gc, "n_open": len(rows), "attempts": attempts, "cnt": cnt, "n_views": len(gc["views"]),
            "cp": {s: C2.compact(*saved[s], kr, s) for s in C2.STRATS},
            "comm2": {s: C2.compact(L.scaled(saved[s][0], 2), L.scaled(saved[s][1], 2), kr, s) for s in C2.STRATS},
            "boot": C2.bootstrap_pair(ws["S3"], ws["S4"], kr), "nowin": C2.subset_pair(ws["S3"], ws["S4"], kr), "dsr": C2.dsr_table(ws, rows, attempts, kr),
            "corr": {s: corr_of(inp, kr, s) for s in C2.STRATS}, "yr": {s: C2.year_rows(*saved[s], kr) for s in C2.STRATS},
            "tick": {s: {key: C2.ticker_rows(ws[s], key, gc["shares"][key][s]) for key in (C2.MAIN, C2.P25)} for s in C2.STRATS}, "dv": dv_values(inp, gc),
            "epy": {s: {key: C2.entries_per_ticker_year(ws[s], key) for key in (C2.MAIN, C2.P25)} for s in C2.STRATS},
            "epy_base": {s: {key: C2.entries_per_ticker_year(inp["base"][s][0], key) for key in (C2.MAIN, C2.P25)} for s in C2.STRATS}}


def build(ctx):
    """Полный текст CEL_ITOG2.md."""
    out = ["# CEL_ITOG2 — итог Т-005 / Т-006 по кругам 8–10: сводка 47 открытий и пакет по лучшему варианту (генерируется `scripts/trend/cel.py --itog2`, не править руками)", "",
           "Периоды: основной — 03.01.2022 … 03.02.2026 (ворота; мера, планка и выбор — по нему); рядом — 2022–2025 (03.01.2022 … 30.12.2025, «как в печати»); январь–февраль 2026 — отдельной строкой "
           "(доходность за период, сделки; Шарп не печатается, по ней ничего не выбирается). Шкала «в год» — календарная; проценты, не bps. Источники: `cel/vorota.csv`, `cel/vorota_k.csv`, `cel/vorota_bd.csv`, "
           "`cel/reestr.csv`, сохранённые ряды `cel/vorota/<№>/`, `cel/itog2/gate_calc.json` (счёт сдвигов на барах ворот, журнал — `cel/ustoj_prosmotry.csv`).", "",
           *DOC1.sec0(ctx), *DOC1.sec1(ctx), *DOC2.sec2a(ctx), *DOC2.sec2b(ctx), *DOC2.sec2c(ctx), *DOC2.sec2d(ctx), *DOC3.sec2e(ctx), *DOC3.sec2f(ctx), *DOC3.sec2g(ctx), *DOC3.sec3(ctx)]
    return "\n".join(out) + "\n"


def cmd_itog2(now=None):
    import chest_lib as CL
    inp = inputs()
    if CACHE.exists():
        gc = json.loads(CACHE.read_text(encoding="utf-8"))
        print(f"счёт на барах ворот не повторяется: {CACHE} есть")
    else:
        gc = calc_gate(inp, now)
        ITOG2.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(gc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"счёт на барах ворот выполнен: {len(gc['views'])} просмотров, журнал {JOURNAL}")
    DOC_PATH.write_text(build(make_ctx(inp, gc, CL.kr_diss())), encoding="utf-8")
    print(f"{DOC_PATH.name} собран (лучший — открытие {inp['num']})")


def vkey(r):
    return (r["strat"], r["param"], str(r["to"]), "" if r["sharpe"] in (None, "") else str(r["sharpe"]))


def check_itog2():
    """Расхождения итога 2: журнал (строки Л33) не равен просмотрам в gate_calc.json; пересчёт не воспроизводил сохранённые ряды; документ не совпадает с пересборкой из файлов. Нет ни кэша, ни документа — пусто."""
    if not CACHE.exists() and not DOC_PATH.exists():
        return []
    if not CACHE.exists():
        return [f"{CACHE.name} нет (cel.py --itog2)"]
    import chest_lib as CL
    gc, bad = json.loads(CACHE.read_text(encoding="utf-8")), []
    jr = [j for j in CALC.read_journal_all(JOURNAL) if j["param"].startswith(CALC.L33_TAG)]
    if [vkey(j) for j in jr] != [vkey(j) for j in gc["views"]]:
        bad.append("журнал просмотров (строки Л33) не равен просмотрам в cel/itog2/gate_calc.json")
    if any(v is None or v > 1e-9 for v in gc["reproduce_maxdiff"].values()):
        bad.append("itog2/gate_calc.json: пересчёт не воспроизводил сохранённые ряды открытия")
    if not DOC_PATH.exists():
        return bad + ["CEL_ITOG2.md нет"]
    if DOC_PATH.read_text(encoding="utf-8") != build(make_ctx(inputs(), gc, CL.kr_diss())):
        bad.append("CEL_ITOG2.md не совпадает с пересборкой из файлов")
    return bad


if __name__ == "__main__":
    assert vkey({"strat": "S3", "param": "p", "to": 25, "sharpe": 0.5}) == ("S3", "p", "25", "0.5") and np.isclose(1.0, 1.0)
    print("OK")
