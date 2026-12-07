"""Т-007, Л35: команда `cel.py --itog3 [--nomer N]` — отчёт `CEL_ITOG3.md` по лучшей паре `dv` (обе точки `+dv`; наименьшая `mera_pair_k` основного периода; номер можно задать). Читает ТОЛЬКО файлы:
`cel/vorota.csv`, `cel/vorota_k.csv`, `cel/vorota_bd.csv`, `cel/reestr.csv` и сохранённые ряды `cel/vorota/<№>/`; бары ворот не читает, `D.gate()` не вызывает. Просмотр «без сессий 2023 года» дописывается
в `cel/ustoj_prosmotry.csv` строками с меткой «Л35:» один раз (повтор строк не добавляет). Все таблицы — в блоках ``` не шире 60 знаков."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_itog2_calc as C2  # noqa: E402
import cel_itog3_calc as C3  # noqa: E402
import cel_itog3_dev as DV  # noqa: E402
import cel_itog3_doc as DOC  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_run as R  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as S3  # noqa: E402
import cel_svodk as SVODK  # noqa: E402
import cel_vorota as V  # noqa: E402

ITOG3 = D.ROOT / "docs" / "plany" / "trend" / "CEL_ITOG3.md"
JOURNAL = R.CEL / "ustoj_prosmotry.csv"
TAG = CALC.L35_TAG
VIEW = f"{TAG} без сессий {C3.YEAR} года"
WIDTH = SV.WIDTH


def add_args(ap):
    """Аргументы команды для `cel.py`."""
    ap.add_argument("--itog3", action="store_true", help="Л35: отчёт Т-007 по лучшей паре dv (CEL_ITOG3.md; читает только сохранённые файлы, бары ворот не читает)")
    ap.add_argument("--nomer", type=int, metavar="N", help="с --itog3: номер открытия (по умолчанию — лучшая пара dv)")


def wide_lines(text, width=WIDTH):
    """Строки внутри блоков ``` шире `width` знаков (не байтов)."""
    return [x for x in SV.fenced_lines(text) if len(x) > width]


def twin_num(rows, row):
    """Номер открытия-двойника `exd` (те же имена, `+dv` заменено на `+exd` в обеих точках) или None."""
    if not S3.is_dv_pair(row):
        return None
    t3, t4 = (row[s][: -len("+dv")] + "+exd" for s in ("s3", "s4"))
    return next((int(r["num"]) for r in rows if r["s3"] == t3 and r["s4"] == t4), None)


def journal_rows(now, row, vc, vn):
    """Строки журнала просмотров (столбцы Т-004) по одной на стратегию: показатели основного периода без сессий 2023 года (close; next — `sharpe_next`, `ret_next`)."""
    out = []
    for s in K.STRATS:
        c, n = vc[s], vn[s]
        out.append({"time": now, "strat": s, "param": VIEW, "from": "", "to": C3.YEAR, "name": row[s.lower()], "sharpe": c["sharpe"], "ret": c["ret_k"], "expo": c["expo"], "tpy": c["tpy_k"],
                    "dd": c["dd"], "wr_t": c["wr_t"], "mera_t": c["mera_k"], "sharpe_next": n["sharpe"], "ret_next": n["ret_k"]})
    return out


def append_once(path, rows):
    """Дописать строки просмотра, которых в журнале ещё нет (ключ — param, strat, name); прежние строки не меняются. Возвращает число дописанных."""
    have = {(j["param"], j["strat"], j["name"]) for j in CALC.read_journal_all(path)}
    new = [r for r in rows if (r["param"], r["strat"], r["name"]) not in have]
    if new:
        CALC.append_journal(path, new)
    return len(new)


def inputs(nomer=None, vorota=None, root=None):
    """Файлы и сохранённые ряды выбранной пары."""
    vp = Path(V.VOROTA if vorota is None else vorota)
    root = Path(R.CEL / "vorota" if root is None else root)
    rows, kmap = V.read_rows(vp), SVODK.by_num(K.read_csv_rows(vp.parent / K.NAME))
    num = S3.best_dv_num(rows, kmap) if nomer is None else int(nomer)
    row = next((r for r in rows if int(r["num"]) == num), None)
    if row is None:
        raise SystemExit(f"--nomer {nomer}: нет такого открытия (есть 1–{len(rows)})")
    bd = {}
    for x in BD.read_bd(vp.parent / BD.NAME):
        bd.setdefault(x["num"], {})[x["period"]] = x
    return {"rows": rows, "kmap": kmap, "bd": bd, "num": num, "row": row, "root": root, "saved": L.load_pair(num, row, root), "vorota": vp}


def make_ctx(inp, reestr, kr):
    """Всё для документа из файлов и сохранённых рядов."""
    saved, rows, num = inp["saved"], inp["rows"], inp["num"]
    att_lines, attempts = SV.attempts_table(reestr, len(rows))
    wc = {s: saved[s][0] for s in K.STRATS}
    wn = {s: saved[s][1] for s in K.STRATS}
    keys = (K.MAIN, "2022_2025")
    loader = lambda r: L.load_pair(r["num"], r, inp["root"])  # noqa: E731
    return {**inp, "attempts": attempts, "att_lines": att_lines, "kr": kr, "cnt": SV.sign_rows(reestr, rows)[0], "twin": twin_num(rows, inp["row"]),
            "dsr": SVODK.dsr_best(num, rows, loader, kr, attempts), "dsr_ref": DV.dsr_distinct(num, rows, loader, kr, attempts), "dev": DV.dev_pair(reestr, inp["row"], D.read_rate("razrabotka")),
            "expo_y": {s: DV.expo_by_period(wc[s], L.PERIODS) for s in K.STRATS}, "epy": {s: {k: C2.entries_per_ticker_year(wc[s], k) for k in keys} for s in K.STRATS},
            "years": {s: L.period_rows(wc[s], wn[s], kr) for s in K.STRATS}, "wo_c": {k: C3.without_pair(wc, kr, k) for k in keys}, "wo_n": C3.without_pair(wn, kr, K.MAIN)}


def cmd_itog3(nomer=None, path=ITOG3, journal=JOURNAL, now=None):
    import chest_lib as CL
    inp = inputs(nomer)
    ctx = make_ctx(inp, SV.read_reestr_all(), CL.kr_diss())
    text = DOC.build(ctx)
    bad = wide_lines(text)
    if bad:
        raise SystemExit(f"--itog3: строки таблицы шире {WIDTH} знаков: {bad[:2]}")
    added = append_once(journal, journal_rows(now or datetime.now().strftime("%Y-%m-%d %H:%M:%S"), inp["row"], ctx["wo_c"][K.MAIN], ctx["wo_n"]))
    Path(path).write_text(text, encoding="utf-8")
    print(text)
    print(f"{Path(path).name} записан (пара — открытие {inp['num']}); строк «{TAG}» дописано в журнал: {added}")
    return ctx


if __name__ == "__main__":
    assert wide_lines("```\n" + "x" * 61 + "\n```") and not wide_lines("```\n" + "я" * 60 + "\n```") and not wide_lines("слово " * 30)
    print("OK")
