"""Оценка закрытых пар перспективного выпуска DRe (`DRE/KRITERII.md` разд. 2, 6, 7; формат `dre-fwd-1`). Только читает, кроме `--write`.

Для каждой строки журнала `data/dre_fwd/vypusk/dre_fwd.jsonl`, чья цель t⁺ закрыта (в манифесте `data/fwd2` main всех 18 инструментов и бар SBER 18:40), считается RV t⁺:
  путь 1 — цепочка: `daily.build_daily` (`fwd_k1.build_daily_sber`), цель пары = следующая строка дневного ряда (`hp_har.target_of`);
  путь 2 — независимый: бары SBER при cut = t⁺, основная сессия 10:00…18:40, свой счёт r и Σr²·1e4, t⁺ и d по `cal_at(t⁺)`.
Пути обязаны совпасть побитно; для t⁺ ≤ 2026-11-10 — ещё и с `rck.parquet`. QLIKE l = RV/F − ln(RV/F) − 1; d¹ = L(W9) − L(DRe), d² = L(DRr) − L(DRe), D^b = d¹ − 0,03·L(b).
Сводка — промежуточная (KRITERII разд. 6): без p-значений, интервалов и решений. `prospective` и `retro` — раздельно.
CLI: `--show` | `--write` (FWD_EVAL.csv/.md; иное содержимое — новая версия с суффиксом даты, старое не перезаписывается) | `--check`; `--out DIR` — каталог записи (по умолчанию DRE/).
Запуск: python3 -W ignore -m models_v2.s18.dre_fwd_eval --show
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s10 import hp_har as HH
from models_v2.s17 import fwd_k1
from models_v2.s19 import dre2_cal as CAL
from models_v2.s19 import dre2_io as IO
from models_v2.s19 import dre2_vypusk as V
from models_v2.s19.dre2_src import INSTRUMENTS, R2_END, Src2

VERSION = "dre-fwd-eval-1"
ROOT = IO.ROOT
DRE = ROOT / "docs/otchety/harj_struct/DRE"
JOURNAL = ROOT / "data/dre_fwd/vypusk/dre_fwd.jsonl"
MANIFEST = ROOT / "data/fwd2/manifest.jsonl"
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
BASE = "FWD_EVAL"
KEYS = V.F_KEYS
HEAD = ["d", "t_plus", "status", "t_plus_changed", "issued_at", "rv", "rv_check"]
LC = ["l_" + k for k in KEYS]
DC = ["d1", "d2", "dk2", "dk3", "dbar"]
COLS = HEAD + LC + DC
NUM = ["rv"] + LC + DC
STATUS_LINE = "промежуточная сводка по сохранённым прогнозам и закрытым целям (KRITERII разд. 6): без p-значений, интервалов и решений"
SHOW6 = ("DRe", "DRr", "W9", "K1", "K2", "K3")


def ql(rv: float, f: float) -> float:
    """QLIKE: l = RV/F − ln(RV/F) − 1 (RV и F в %²)."""
    if not (rv > 0 and f > 0 and math.isfinite(rv) and math.isfinite(f)):
        raise IO.Refusal("QLIKE: RV и F должны быть конечны и > 0 (подстановок нет, Д4)")
    r = rv / f
    return r - math.log(r) - 1.0


def diffs(l: dict) -> dict:
    d1 = l["W9"] - l["DRe"]
    return {"d1": d1, "d2": l["DRr"] - l["DRe"], "dk2": d1 - 0.03 * l["K2"], "dk3": d1 - 0.03 * l["K3"], "dbar": d1 - 0.03 * (l["K2"] + l["K3"]) / 2}


def rv_chain(src, cut) -> dict:
    """{d: (t⁺, RV_t⁺)} по цепочке: следующая строка дневного ряда SBER на cut (как `hp_har.target_of`)."""
    p = HH.H.make_panel(fwd_k1.build_daily_sber(cut, src))
    rows = np.arange(len(p.dates) - 1)
    t, rv = HH.target_of(p, rows)
    return {pd.Timestamp(a): (pd.Timestamp(b), float(c)) for a, b, c in zip(p.dates[rows], t, rv)}


def rv_indep(src, d, t) -> float:
    """Независимый путь: бары SBER при cut = t⁺, основная сессия 10:00…18:40, свой счёт r; t⁺ — канонический день сразу после d по `cal_at(t⁺)`."""
    dates = list(CAL.cal_at(t, src)["date"])
    if not dates or dates[-1] != t or len(dates) < 2 or dates[-2] != d:
        raise IO.Refusal("%s: по cal_at(t⁺) день t⁺ не следует сразу за d %s" % (t.date(), d.date()))
    b = src.bars("SBER", t)
    b = b[b["begin"].dt.normalize() == t].sort_values("begin")
    mn = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b = b[(mn >= 600) & (mn <= 18 * 60 + 40)]
    if len(b) < D.MIN_BARS:
        raise IO.Refusal("%s: баров основной сессии %d < %d" % (t.date(), len(b), D.MIN_BARS))
    lc = np.log(b["close"].to_numpy(float))
    r = np.empty(len(b))
    r[0] = np.log(float(b["close"].iloc[0]) / float(b["open"].iloc[0]))
    r[1:] = lc[1:] - lc[:-1]
    return float(pd.Series(r ** 2).groupby(np.zeros(len(r))).sum().iloc[0] * D.SCALE)


def closed(src, t) -> tuple:
    """(закрыта?, причина): main всех 18 инструментов в манифесте (t⁺ > 2026-11-10) и бар SBER 18:40."""
    t = pd.Timestamp(t).normalize()
    if t > R2_END:
        mf = src.manifest()
        miss = [i for i in INSTRUMENTS if (i, t, "main") not in mf]
        if miss:
            return False, "в манифесте нет main: %s" % (",".join(miss) if len(miss) < 4 else "%d инструментов" % len(miss))
    b = src.begins("SBER", t)
    if not (b["begin"] == t + pd.Timedelta(hours=18, minutes=40)).any():
        return False, "нет бара SBER 18:40"
    return True, ""


def split_rows(rows: list) -> tuple:
    """(первая выпущенная строка на каждый d — в критерий идёт первая, KRITERII п. 7; строки «нет выпуска» дней без выпуска)."""
    issued, seen = [], set()
    for r in rows:
        if r["status"] != V.ST_N and r["d"] not in seen:
            seen.add(r["d"])
            issued.append(r)
    return issued, [r for r in rows if r["status"] == V.ST_N and r["d"] not in seen]


def pair_row(r: dict, t, rv: float, check: str) -> dict:
    l = {k: ql(rv, r["F"][k]) for k in KEYS}
    row = {"d": r["d"], "t_plus": str(t.date()), "status": r["status"], "t_plus_changed": t != pd.Timestamp(r["t_plus_exp"]), "issued_at": r["issued_at"], "rv": rv, "rv_check": check}
    row.update({"l_" + k: v for k, v in l.items()})
    row.update(diffs(l))
    return row


def rck_rv(t, rck: pd.DataFrame):
    x = rck[rck["t_plus"] == t]
    return None if x.empty else (pd.Timestamp(x["d"].iloc[0]), float(x["rv"].iloc[0]))


def evaluate(raw: bytes, src=None, rck_path=RCK) -> dict:
    """pairs (закрытые), open_ (цель не закрыта), refused («нет выпуска»), bad (расхождения путей RV; непустой — запись отказана)."""
    src = src or Src2()
    issued, refused = split_rows([json.loads(x) for x in raw.decode("utf-8").splitlines()])
    chain, rck = rv_chain(src, src.last_session()), pd.read_parquet(rck_path, columns=["d", "t_plus", "rv"])
    out = {"pairs": [], "open_": [], "refused": refused, "bad": []}
    for r in issued:
        d, t_exp = pd.Timestamp(r["d"]), pd.Timestamp(r["t_plus_exp"])
        t, rv = chain.get(d, (t_exp, None))
        ok, why = closed(src, t) if rv is not None else (False, "цели нет в дневном ряду")
        if not ok:
            out["open_"].append({"d": r["d"], "t_plus": str(t.date()), "status": r["status"], "why": why})
            continue
        rv2, ref = rv_indep(src, d, t), rck_rv(t, rck)
        if rv != rv2:
            out["bad"].append("%s: RV цепочки %r ≠ независимой %r" % (t.date(), rv, rv2))
        if ref is not None and (ref[1] != rv or ref[0] != d):
            out["bad"].append("%s: ≠ rck.parquet (%r, d %s)" % (t.date(), ref[1], ref[0].date()))
        if ref is None and t <= R2_END:
            out["bad"].append("%s: t⁺ ≤ 2026-11-10, но пары нет в rck.parquet" % t.date())
        out["pairs"].append(pair_row(r, t, rv, "rck+цепочка+независимо" if ref is not None else "цепочка+независимо"))
    out["pairs"].sort(key=lambda x: (x["t_plus"], x["d"]))
    return out


def summarize(rows: list):
    """Средние QLIKE рядов, суммы и средние разностей, Δ % DRe к W9 и DRr, A_b = 100(Q_W9 − Q_DRe)/Q_b (п. п.). Нет пар — None."""
    if not rows:
        return None
    n = len(rows)
    q = {k: sum(r["l_" + k] for r in rows) / n for k in KEYS}
    s = {c: sum(r[c] for r in rows) for c in DC}
    return {"n": n, "q": q, "sum": s, "mean": {c: s[c] / n for c in DC}, "delta_w9": pct(q["DRe"] - q["W9"], q["W9"]), "delta_drr": pct(q["DRe"] - q["DRr"], q["DRr"]),
            "A_K2": pct(q["W9"] - q["DRe"], q["K2"]), "A_K3": pct(q["W9"] - q["DRe"], q["K3"])}


def pct(a: float, base: float) -> float:
    """100·a/base; база 0 (все потери нулевые) — nan, не ошибка и не подстановка."""
    return 100 * a / base if base != 0 else float("nan")


def f4(x) -> str:
    return "%.4f" % x if isinstance(x, float) else str(x)


def show_pairs(pairs: list) -> list:
    out = ["| d | t⁺ | статус | RV | " + " | ".join("l " + k for k in SHOW6) + " | d¹ | d² | D^K2 | D^K3 |", "|" + "---|" * (8 + len(SHOW6))]
    for r in pairs:
        cells = [r["d"], r["t_plus"], r["status"], f4(r["rv"])] + [f4(r["l_" + k]) for k in SHOW6] + [f4(r[c]) for c in ("d1", "d2", "dk2", "dk3")]
        out.append("| " + " | ".join(cells) + " |")
    return out


def show_summary(pairs: list) -> list:
    out = []
    for st in (V.ST_P, V.ST_R):
        s = summarize([r for r in pairs if r["status"] == st])
        out += ["", "### %s" % st]
        if s is None:
            out.append("нет закрытых пар")
            continue
        out += ["закрытых пар: %d" % s["n"], "средние QLIKE: " + "; ".join("%s %s" % (k, f4(v)) for k, v in s["q"].items()),
                "накопленные разности (сумма / среднее): " + "; ".join("%s %s / %s" % (c, f4(s["sum"][c]), f4(s["mean"][c])) for c in DC),
                "Δ %% DRe к W9: %s; к DRr: %s; A_K2: %s п. п.; A_K3: %s п. п." % (f4(s["delta_w9"]), f4(s["delta_drr"]), f4(s["A_K2"]), f4(s["A_K3"]))]
    return out


def body_a(res_pairs: list, refused: list) -> str:
    """Часть md, выводимая только из таблицы пар и журнала (её сверяет `--check`)."""
    out = ["## Пары (закрытые цели)", ""] + show_pairs(res_pairs) + ["", "## Сводка (раздельно по статусу даты)"] + show_summary(res_pairs)
    out += ["", "## Нет выпуска"] + (["- d %s: %s" % (r["d"], r["reason"]) for r in refused] or ["нет строк"])
    return "\n".join(out) + "\n"


def body_b(open_: list) -> str:
    return "\n".join(["", "## Цель не закрыта (перечень на момент записи)"] + (["- d %s → t⁺ %s (%s): %s" % (o["d"], o["t_plus"], o["status"], o["why"]) for o in open_] or ["нет"])) + "\n"


def csv_body(pairs: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for r in pairs:
        w.writerow([repr(r[c]) if c in NUM else ("true" if r[c] is True else "false" if r[c] is False else r[c]) for c in COLS])
    return buf.getvalue()


def parse_csv(text: str) -> tuple:
    """(шапка {ключ: значение}, строки с числами float, тело csv текстом)."""
    lines = text.splitlines(keepends=True)
    hdr = dict(x[2:].rstrip("\n").split(": ", 1) for x in lines if x.startswith("# "))
    body = "".join(x for x in lines if not x.startswith("# "))
    rows = [{**r, **{c: float(r[c]) for c in NUM}, "t_plus_changed": r["t_plus_changed"] == "true"} for r in csv.DictReader(io.StringIO(body))]
    return hdr, rows, body


def meta(raw: bytes, code_sha: str, n_pairs: int) -> dict:
    return {"v": VERSION, "статус": STATUS_LINE, "written_at": V.now_msk().isoformat(), "code_sha256": code_sha, "journal_sha256": IO.sha_bytes(raw), "journal_bytes": len(raw),
            "journal_rows": len(raw.splitlines()), "manifest_sha256": IO.sha_file(MANIFEST), "manifest_bytes": MANIFEST.stat().st_size, "n_pairs": n_pairs}


def versions(out: Path) -> list:
    return sorted(out.glob(BASE + ".csv")) + sorted(out.glob(BASE + "_*.csv"))


def md_of(hdr: dict, a: str, b: str) -> str:
    return "# FWD_EVAL — закрытые пары выпуска DRe\n\n" + "\n".join("- %s: %s" % kv for kv in hdr.items()) + "\n\n" + a + b


def do_write(out: Path, res: dict, hdr: dict) -> list:
    """Единственная функция записи. Тот же csv и тот же md, что в последней версии, — noop; иное — новая версия FWD_EVAL_<дата>[_n]; старое не перезаписывается."""
    a, b, body, vs = body_a(res["pairs"], res["refused"]), body_b(res["open_"]), csv_body(res["pairs"]), versions(out)
    if vs:
        last_md = vs[-1].with_suffix(".md")
        if parse_csv(vs[-1].read_text(encoding="utf-8"))[2] == body and last_md.exists() and last_md.read_text(encoding="utf-8").endswith(a + b):
            return ["noop: %s совпадает с последней версией" % vs[-1].name]
    stem = BASE if not vs else "%s_%s" % (BASE, hdr["written_at"][:10])
    k = 1
    while (out / (stem + ".csv")).exists() or (out / (stem + ".md")).exists():
        k += 1
        stem = "%s_%s_%d" % (BASE, hdr["written_at"][:10], k)
    text = "".join("# %s: %s\n" % kv for kv in hdr.items()) + body
    return [IO.write_once(out / (stem + ".csv"), text) + " " + stem + ".csv", IO.write_once(out / (stem + ".md"), md_of(hdr, a, b)) + " " + stem + ".md"]


def check(out: Path, raw: bytes, res_fn) -> tuple:
    """(проблемы, заметки). Последняя версия: префикс журнала и манифеста по sha шапки, пересчёт строк, md = таблица + журнал."""
    vs = versions(out)
    if not vs:
        return ["нет записанной версии в %s" % out], []
    hdr, rows, body = parse_csv(vs[-1].read_text(encoding="utf-8"))
    bad, note = [], []
    for nm, p, raw_p in (("journal", JOURNAL, raw), ("manifest", MANIFEST, MANIFEST.read_bytes())):
        n = int(hdr[nm + "_bytes"])
        if IO.sha_bytes(raw_p[:n]) != hdr[nm + "_sha256"]:
            bad.append("%s: префикс %d байт ≠ sha шапки (прежние строки изменены)" % (nm, n))
    if IO.sha_file(Path(__file__)) != hdr["code_sha256"]:
        note.append("код изменён после записи; значения проверены пересчётом")
    res = res_fn(raw)
    bad += res["bad"]
    cur = {r["d"]: r for r in res["pairs"]}
    for r in rows:
        c = cur.get(r["d"])
        if c is None or csv_body([c]).splitlines()[1] != csv_body([r]).splitlines()[1]:
            bad.append("d %s: строка файла ≠ пересчёту" % r["d"])
    prefix = [json.loads(x) for x in raw[:int(hdr["journal_bytes"])].decode("utf-8").splitlines()]
    md = vs[-1].with_suffix(".md")
    if not md.exists():
        bad.append("нет md версии %s" % vs[-1].name)
    elif body_a(rows, split_rows(prefix)[1]) not in md.read_text(encoding="utf-8"):
        bad.append("%s: таблица, сводка или «нет выпуска» ≠ выводимым из csv и журнала" % md.name)
    new = len(set(cur) - {r["d"] for r in rows})
    if new:
        note.append("закрытых пар, не записанных в версию: %d" % new)
    return bad, note


def main(argv: list) -> int:
    modes = [m for m in ("--show", "--write", "--check") if m in argv]
    if len(modes) != 1:
        print("usage: python3 -W ignore -m models_v2.s18.dre_fwd_eval --show | --write | --check [--out DIR]")
        return 2
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else DRE
    raw, m0 = JOURNAL.read_bytes(), IO.sha_file(MANIFEST)
    src = Src2()
    res_fn = lambda r: evaluate(r, src)  # noqa: E731
    if modes[0] == "--check":
        bad, note = check(out, raw, res_fn)
        print("\n".join(["FAIL " + x for x in bad] + ["note: " + x for x in note] + ([] if bad else ["ok: последняя версия совпадает с пересчётом"])))
        return 1 if bad else 0
    res = res_fn(raw)
    if IO.sha_file(MANIFEST) != m0 or JOURNAL.read_bytes() != raw:
        raise IO.Refusal("журнал или манифест менялись во время счёта — повторить")
    if modes[0] == "--show":
        print("\n".join(show_pairs(res["pairs"]) + show_summary(res["pairs"]) + [""] + ["не закрыта: d %s → t⁺ %s (%s): %s" % (o["d"], o["t_plus"], o["status"], o["why"]) for o in res["open_"]]
                        + ["нет выпуска: d %s: %s" % (r["d"], r["reason"]) for r in res["refused"]] + ["РАСХОЖДЕНИЕ " + x for x in res["bad"]]))
        return 1 if res["bad"] else 0
    if res["bad"]:
        print("\n".join("ОТКАЗ до записи: " + x for x in res["bad"]))
        return 1
    print("\n".join(do_write(out, res, meta(raw, IO.sha_file(Path(__file__)), len(res["pairs"])))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
