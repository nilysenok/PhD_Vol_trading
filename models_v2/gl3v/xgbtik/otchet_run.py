"""Отчёт круга. Открытие full и 2019 — ТОЛЬКО по команде владельца:

  python3 -m models_v2.gl3v.xgbtik.otchet_run --otkryt --stupeni T1,T3a --krug 1 --da "да, 05.12.2026 ..."
  python3 -m models_v2.gl3v.xgbtik.otchet_run --check --krug 1        # пересборка открытых ступеней без записи, сверка с файлами
  python3 -m models_v2.gl3v.xgbtik.otchet_run --peresobrat --krug 1   # пересборка по парам из POPYTKI.csv, без новых попыток (повторные просмотры)
  python3 -m models_v2.gl3v.xgbtik.otchet_run --suhoj --stupeni T3a   # полнота и формат ячеек; считает только dev (t⁺ ≤ 31.12.2021)
  python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka [--check]      # правило X-012 (одностороннее): OTCHET_TIK.md, svodka/, STUPENI.csv; см. otchet_svodka

Порядок `--otkryt`: проверка строки решения и готовности всех ячеек (прогнозы не читаются) → запись попыток в POPYTKI.csv → расчёт
и запись `krug_N/`. Отчёт круга N строится по всем парам из POPYTKI.csv с кругом ≤ N (повторимо `--check`).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys

import pyarrow.parquet as pq

from models_v2.gl3v.common import data

from . import otchet_md, otchet_metrika as M, otchet_popytki as P, otchet_tablicy as T, otchet_vybor as V, store
from .consts import ANCHORS, HORIZONS, STAGES

DA_RE = re.compile(r"\d{2}\.\d{2}\.\d{4}")
COLUMNS = {"ticker", "date", "tdate", "rv", "y", "yhat", "s2_tr", "s2_val"}


class Refusal(Exception):
    """Открытие не выполнено; прогнозы не читались."""


def unknown_stages(ctx: P.Ctx, krug: int) -> None:
    """Отказ, если в POPYTKI.csv (круг ≤ N) есть ступень, которой нет в реестре процесса: обёртка не зарегистрировала её (баг 05.12.2026: KeyError ПОСЛЕ записи попыток)."""
    bad = [s for s in P.counts(ctx, krug)["stupeni"] if s not in STAGES]
    if bad:
        raise Refusal(f"ступени {bad} из {ctx.popytki.name} не зарегистрированы в этой команде; попытки и просмотры не записаны, прогнозы не читались")


def build(ctx: P.Ctx, krug: int, log=print) -> dict:
    unknown_stages(ctx, krug)
    cnt = P.counts(ctx, krug)
    if not cnt["stupeni"]:
        raise Refusal(f"в {ctx.popytki.name} нет попыток круга ≤ {krug}")
    targets = M.load_targets(ctx.tseli)
    forms = {s: [f for f in M.FORMS if any(r["stupen"] == s and r["forma"] == f for r in cnt["pop"])] for s in cnt["stupeni"]}
    R = M.evaluate(cnt["stupeni"], ctx.cells, log, forms)  # только формы, открытые по POPYTKI.csv (круг ≤ N)
    sel = V.select(T.cands(R), targets)
    return {"STUPENI.csv": T.stupeni(R, targets), "VYBOR.csv": T.vybor(sel, targets), "TIKERY.csv": T.tikery(R, sel),
            "PO_GODAM.csv": T.po_godam(R, sel), "SPRAVKA.csv": otchet_md.spravka(R, targets, ctx, ctx.doc / "OCENKA_dev.csv"),
            f"OTCHET_KRUG_{krug}.md": otchet_md.report(krug, R, targets, sel, cnt, ctx)}


def otkryt(ctx: P.Ctx, stages: list, krug: int, da: str, log=print) -> int:
    if not stages or any(s not in STAGES for s in stages):
        raise Refusal(f"неизвестная ступень в списке {stages}; допустимы {list(STAGES)}")
    if not DA_RE.search(da or ""):
        raise Refusal("нет строки решения владельца с датой (ДД.ММ.ГГГГ) в --da")
    unknown_stages(ctx, krug)
    for s in stages:
        ok, need = P.ready(s, ctx.cells)
        if ok != need:
            raise Refusal(f"ступень {s} не готова: ячеек {ok} из {need}; full не открыт, прогнозы не читались")
    new, rep = P.register(ctx, stages, krug, da)
    log(f"попыток добавлено {len(new)}, повторных просмотров {len(rep)}")
    files = build(ctx, krug, log)
    out = ctx.krug_dir(krug)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    log(f"записано {len(files)} файлов в {out}")
    return 0


def peresobrat(ctx: P.Ctx, krug: int, log=print, da: str = "") -> int:
    """Пересборка круга по парам, УЖЕ записанным в POPYTKI.csv (круг ≤ N): новых попыток нет; каждая пара — «повторный просмотр» в PROSMOTRY.csv.

    Готовность ячеек проверяется до записи; формы пары — только из POPYTKI.csv (build)."""
    unknown_stages(ctx, krug)
    cnt = P.counts(ctx, krug)
    if not cnt["stupeni"]:
        raise Refusal(f"в {ctx.popytki.name} нет попыток круга ≤ {krug}")
    for s in cnt["stupeni"]:
        ok, need = P.ready(s, ctx.cells)
        if ok != need:
            raise Refusal(f"ступень {s} не готова: ячеек {ok} из {need}; full не открыт, прогнозы не читались")
    stamp, text = f"{ctx.now():{P.FMT}}", da or "пересборка круга по уже открытым парам (--peresobrat), новых попыток нет"
    rep = [{"data_vremya": stamp, "krug": krug, "stupen": r["stupen"], "forma": r["forma"], "okna_otkryty": P.OPENED,
            "reshenie_vladeltsa": text, "primechanie": "повторный просмотр"} for r in cnt["pop"]]
    P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, rep)
    log(f"попыток добавлено 0, повторных просмотров {len(rep)}")
    files = build(ctx, krug, log)
    out = ctx.krug_dir(krug)
    out.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (out / name).write_text(body, encoding="utf-8")
    log(f"записано {len(files)} файлов в {out}")
    return 0


def check(ctx: P.Ctx, krug: int, log=print) -> int:
    files, bad = build(ctx, krug, log), []
    for name, text in files.items():
        path = ctx.krug_dir(krug) / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            bad.append(name)
    log("расхождение: " + ", ".join(bad) if bad else f"сверка: {len(files)} файлов совпали")
    return 1 if bad else 0


def suhoj(ctx: P.Ctx, stages: list, log=print) -> int:
    """Полнота (все якоря), формат (столбцы), М17 dev по формам; сверка с OCENKA_dev.csv. Строки после 2021 не читаются и не считаются."""
    ref, path = {}, ctx.doc / "OCENKA_dev.csv"
    if path.exists():
        with open(path, newline="") as fh:
            ref = {(r["stupen"], int(r["h"]), r["forma"]): float(r["znachenie"]) for r in csv.DictReader(fh) if r["metrika"] == "M17"}
    bad = 0
    for s in stages:
        ok, need = P.ready(s, ctx.cells)
        log(f"{s}: ячеек готово {ok} из {need}")
        bad += ok != need
        if ok != need:
            continue
        for h in HORIZONS:
            for y in ANCHORS:  # формат — по схеме файла (строки не читаются)
                for t in (["ALL"] if STAGES[s][1] else data.TICKERS):
                    bad += not COLUMNS <= set(pq.read_schema(store.paths(s, t, h, y, ctx.cells)[0]).names)
            rows = M.read_rows(s, h, ctx.cells, M.YEARS_DEV, M.TMAX_DEV, strict=False)
            for f, v in M.dev_only(rows).items():
                r = ref.get((s, h, f))
                note = "" if r is None else f"; OCENKA_dev {r:.6f} {'совпало' if abs(r - v) < 1e-9 else 'РАСХОДИТСЯ'}"
                bad += r is not None and abs(r - v) >= 1e-9
                log(f"{s} h{h} {f}: М17 dev {v:.6f}{note}")
    log("сухая проверка: ошибок нет" if not bad else f"сухая проверка: ошибок {bad}")
    return 1 if bad else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--svodka" in argv:  # сводка по правилу X-012: ступени st2–st8 регистрируются там (otchet_svodka.register_all)
        from . import otchet_svodka
        return otchet_svodka.main([a for a in argv if a != "--svodka"])
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for k in ("otkryt", "check", "suhoj", "peresobrat"):
        g.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--stupeni", default="")
    ap.add_argument("--krug", type=int)
    ap.add_argument("--da", default="")
    a = ap.parse_args(argv)
    ctx, stages = P.Ctx(), [s for s in a.stupeni.split(",") if s]
    try:
        if a.suhoj:
            return suhoj(ctx, stages)
        if a.krug is None:
            raise Refusal("нужен --krug N")
        if a.peresobrat:
            return peresobrat(ctx, a.krug, da=a.da)
        return otkryt(ctx, stages, a.krug, a.da) if a.otkryt else check(ctx, a.krug)
    except (Refusal, ValueError) as e:
        print(f"ОТКАЗ: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
