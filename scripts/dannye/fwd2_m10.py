#!/usr/bin/env python3
"""Загрузчик нового раунда M10 (E1, Ж-302): SBER, 16 бумаг пула, IMOEX -> data/fwd2/<SECID>/<SECID>_<день>_main|full.parquet.
main (бары дня с begin <= 18:50): только если есть бар 18:40 и часы >= d 18:50 + задержка. full (все бары дня): только после конца дня.
Файл дня неизменяем (тот же — no-op, иной — отказ). Манифест data/fwd2/manifest.jsonl только дописывается.
Дни 03…10.11 сверяются с data/fwd/* побарно; расхождение — отказ до записи. Не пришло — день не пишется, подстановок нет (Д4).
Сеть: только GET к iss.moex.com (запрос, разбор, пагинация — импорт fwd_sber_m10 / fwd_mkt_m10). Реальный запуск — только координатор.
  python3 scripts/dannye/fwd2_m10.py --fetch --till 2026-11-20 [--from 2026-11-03] [--delay-min 15]
  python3 scripts/dannye/fwd2_m10.py --check      # только чтение (то же, что fwd2_m10_check.py)"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fwd2_m10_io as X  # noqa: E402
from fwd2_m10_io import M, S, Refusal  # noqa: E402


def fetch_instrument(secid, frm, till, get):
    """(бары, число страниц) или исключение: обрыв, неполная пагинация, неразбираемый ответ."""
    pages = S.fetch_pages(frm, till, get) if secid == "SBER" else M.fetch_pages(secid, frm, till, get)
    if not M.pages_ok(pages):
        raise ValueError("страницы идут не подряд или неполны")
    return M.parse_pages([t for _, t in pages]), len(pages)


def _existing(path, new, probs, what):
    """'noop' | 'new'; иное содержимое существующего файла — в probs (отказ)."""
    if not path.exists():
        return "new"
    d = X.diff_frames(pd.read_parquet(path), new)
    if d:
        probs.append(f"{what}: файл дня неизменяем, содержимое иное: {path.name}: {d}")
    return "noop"


def _overlap(secid, day, bars, fwd, probs):
    """День ≤ 10.11: все столбцы и все бары (и часть begin <= 18:50) совпадают с data/fwd/*."""
    if day > X.FWD_LAST or not fwd.exists():
        return
    ref = X.day_bars(pd.read_parquet(fwd), day)
    for name, a, b in (("весь день", bars, ref), ("main", X.main_part(bars, day), X.main_part(ref, day))):
        d = X.diff_frames(a, b)
        if d:
            probs.append(f"{secid} {day} перекрытие ({name}) ≠ data/fwd: {d}")


def plan_instrument(secid, df, frm, till, now, delay_min, out, fwd, probs, skips):
    """Дни одного инструмента -> [dict(secid, day, kind, df, status)]; рано/нет бара — в skips, расхождения — в probs."""
    items, days = [], sorted({t.date() for t in df["begin"]})
    days = [d for d in days if frm <= d <= till]
    if frm <= X.FWD_LAST and fwd.exists():  # день есть в fwd, но не пришёл
        have = {t.date() for t in pd.read_parquet(fwd, columns=["begin"])["begin"]}
        probs += [f"{secid} {d} перекрытие: день есть в data/fwd, но не пришёл" for d in sorted(have) if frm <= d <= min(till, X.FWD_LAST) and d not in days]
    for day in days:
        bars = X.day_bars(df, day)
        if bars["begin"].duplicated().any() or bars[X.PRICE].isna().any().any():
            probs.append(f"{secid} {day}: повторы begin или пропуски в ценах — день не пишется")
            continue
        _overlap(secid, day, bars, fwd, probs)
        main = X.main_part(bars, day)
        got = {}
        if not X.has_need_bar(bars, day):
            skips.append((secid, day, "main", "нет бара 18:40"))
        elif now < X.main_due(day, delay_min):
            skips.append((secid, day, "main", f"рано: до {X.main_due(day, delay_min)}"))
        else:
            got["main"] = main
        if now < X.full_due(day):
            skips.append((secid, day, "full", "день не окончен"))
        else:
            got["full"] = bars
        for kind, frame in got.items():
            st = _existing(X.day_path(out, secid, day, kind), frame, probs, f"{secid} {day} {kind}")
            items.append({"secid": secid, "day": day, "kind": kind, "df": frame, "status": st})
        _pair(secid, day, got, out, probs)
    return items


def _pair(secid, day, got, out, probs):
    """Если на диске уже лежит парный файл дня, main == full[begin <= 18:50]."""
    if len(got) != 1:
        return
    kind = next(iter(got))
    other = X.day_path(out, secid, day, "full" if kind == "main" else "main")
    if not other.exists():
        return
    o = pd.read_parquet(other)
    a, b = (X.main_part(got["full"], day), o) if kind == "full" else (got["main"], X.main_part(o, day))
    d = X.diff_frames(a, b)
    if d:
        probs.append(f"{secid} {day}: main и full несогласованы: {d}")


def run(frm, till, delay_min=15, now=None, get=S.get_text, out=X.OUT, secids=X.INSTRUMENTS, fwd=X.fwd_path):
    """Фаза 1: сеть и проверки (ничего не пишется). Фаза 2: запись файлов и манифеста. Возврат — отчёт."""
    now = now or X.moscow_now()
    if delay_min < X.MIN_DELAY:
        raise Refusal(f"delay-min < {X.MIN_DELAY}: бар 18:50 закрывается в 19:00")
    if frm < X.FROM_MIN or till < frm or till > now.date():
        raise Refusal(f"период {frm}…{till} недопустим (from ≥ {X.FROM_MIN}, till ≥ from, till ≤ {now.date()})")
    items, probs, skips, failed, pages = [], [], [], {}, {}
    for secid in secids:
        try:
            df, pages[secid] = fetch_instrument(secid, frm.isoformat(), till.isoformat(), get)
        except Exception as e:  # обрыв/неполные страницы: инструмент не пишется, ничего не подставляется
            failed[secid] = f"{type(e).__name__}: {e}"
            continue
        items += plan_instrument(secid, df, frm, till, now, delay_min, out, fwd(secid), probs, skips)
    if probs:
        raise Refusal("отказ до записи:\n" + "\n".join(probs))
    rep = {"written": [], "noop": [], "recovered": [], "skipped": skips, "failed": failed}
    with X.Lock(out):
        rows, _ = X.manifest_read(out) if X.manifest_path(out).exists() else ([], b"")
        known = {(r["secid"], r["day"], r["kind"], r["sha256"]) for r in rows}
        for it in items:
            p = X.day_path(out, it["secid"], it["day"], it["kind"])
            if it["status"] == "new":
                X.write_atomic(p, it["df"])
            sha = S.sha256(p)
            key = (it["secid"], it["day"].isoformat(), it["kind"], sha)
            if it["status"] == "noop" and key in known:
                rep["noop"].append(key[:3])
                continue
            X.manifest_append(out, {
                "secid": it["secid"], "day": key[1], "kind": it["kind"], "sha256": sha, "rows": len(it["df"]),
                "first_begin": str(it["df"]["begin"].min()), "last_begin": str(it["df"]["begin"].max()),
                "loaded_at": now.isoformat(timespec="seconds"), "pages": pages[it["secid"]], "delay_min": delay_min,
                "loader_sha256": S.sha256(__file__)})
            rep["written" if it["status"] == "new" else "recovered"].append(key[:3])
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--till")
    ap.add_argument("--from", dest="frm", default=X.FROM_MIN.isoformat())
    ap.add_argument("--delay-min", type=int, default=15)
    a = ap.parse_args(argv)
    if a.check:
        import fwd2_m10_check as C
        return C.main([])
    if not (a.fetch and a.till):
        ap.error("нужно --fetch --till YYYY-MM-DD или --check")
    try:
        rep = run(dt.date.fromisoformat(a.frm), dt.date.fromisoformat(a.till), a.delay_min)
    except Refusal as e:
        print(f"ОТКАЗ: {e}")
        return 2
    print(json.dumps({k: (v if k == "failed" else len(v)) for k, v in rep.items()}, ensure_ascii=False))
    for s in rep["skipped"]:
        print("пропуск", *s)
    for k, v in rep["failed"].items():
        print("СБОЙ СЕТИ", k, v)
    return 3 if rep["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
