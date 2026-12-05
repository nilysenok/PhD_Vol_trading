"""Сводка по одностороннему правилу близости (X-012): отчёт `OTCHET_TIK.md`, `svodka/*.csv` и графы `krug_N/STUPENI.csv`.

  python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka           # пересборка; пары — ТОЛЬКО из POPYTKI.csv; попыток не добавляет;
                                                                  # каждая пара — строка «повторный просмотр» в PROSMOTRY.csv
  python3 -m models_v2.gl3v.xgbtik.otchet_run --svodka --check   # сверка с файлами без записи

Ступени st2–st8 и восемь форм регистрируются по именам (`register_all`; команда-обёртка — `st9_otchet --svodka`); имя ступени из POPYTKI.csv, которого нет в реестре, — отказ до чтения прогнозов.
Общая модель — числа из csv листа spec (`otchet_obshchaya`); Т0 · exp — шесть чисел и мера, если пара есть в POPYTKI.csv (справка, в выбор не входит), иначе только dev.
Отчёт — по правилу X-013 (то же одностороннее правило, что X-012; планки 5 / 3 / 2 %), с таблицей «ход по кругам» (`otchet_krugi`) и оговорками. Метка времени в файлы не пишется (сверка `--check`).
"""
from __future__ import annotations

import sys

from . import consts, otchet_krugi as K, otchet_metrika as M, otchet_obshchaya as G0, otchet_popytki as P, otchet_svodka_csv as C, otchet_svodka_md as MD, otchet_tablicy as T
from .consts import HORIZONS

NOTE = "сводка по правилу X-012 (--svodka), новых попыток нет"


class Refusal(Exception):
    """Сводка не построена; запись ничего не изменила."""


def register_all() -> None:
    """Имена ступеней st2–st7 (st7_stages регистрирует все прежние), st8 и восемь форм (st9_forms, ПОСЛЕДНИМ: прежние register сбрасывают список форм)
    — в реестры ТЕКУЩЕГО процесса. Пары в POPYTKI.csv берутся как есть: форма из пяти старых читается и при восьми включённых."""
    from . import st7_stages, st8_stages, st9_forms
    st7_stages.register()
    st8_stages.register()
    st9_forms.enable()


def state(ctx: P.Ctx, log) -> tuple:
    """(строки POPYTKI, метрики R): готовность ячеек и остатков Т2в проверены ДО чтения прогнозов; формы пары — только из POPYTKI.csv."""
    from . import st6_otchet
    pop = P.read_table(ctx.popytki)
    if not pop:
        raise Refusal(f"в {ctx.popytki.name} нет попыток")
    stages = list(dict.fromkeys(r["stupen"] for r in pop))
    unknown = [s for s in stages if s not in consts.STAGES]
    if unknown:
        raise Refusal(f"ступени {unknown} не зарегистрированы (register_all); прогнозы не читались")
    bad = st6_otchet.precheck(["--check", "--krug", str(max(int(r["krug"]) for r in pop))], ctx)
    if bad:
        raise Refusal(bad)
    for s in stages:
        ok, need = P.ready(s, ctx.cells)
        if ok != need:
            raise Refusal(f"ступень {s} не готова: ячеек {ok} из {need}; прогнозы не читались")
    forms = {s: [f for f in M.FORMS if any(r["stupen"] == s and r["forma"] == f for r in pop)] for s in stages}
    return pop, M.evaluate(stages, ctx.cells, log, forms)


def t0_dev(ctx: P.Ctx) -> dict | None:
    """Т0 (общая модель, exp): М17 dev по ячейкам (t⁺ ≤ 31.12.2021, full не читается); None — ячейки не готовы или ступени нет."""
    if "T0" not in consts.STAGES or P.ready("T0", ctx.cells) != (27, 27):
        return None
    out = {}
    for h in HORIZONS:
        rows = M.read_rows("T0", h, ctx.cells, M.YEARS_DEV, M.TMAX_DEV, strict=False)
        if rows is None:
            return None
        out[h] = M.dev_only(rows, ["exp"])["exp"]
    return out


def counts(ctx: P.Ctx, pop: list, extra: int) -> dict:
    """Попытки, повторные просмотры (+ `extra` строк этой сводки, если она ещё не записана), перечень кругов."""
    krugi = []
    for k in sorted({int(r["krug"]) for r in pop}):
        rr = [r for r in pop if int(r["krug"]) == k]
        krugi.append((k, K.spans([int(r["popytka"]) for r in rr]), len(rr), list(dict.fromkeys(r["stupen"] for r in rr))))
    return {"popytki": len(pop), "last": pop[-1]["popytka"], "prosm": len(P.read_table(ctx.prosmotry)) + extra, "krugi": krugi}


def build(ctx: P.Ctx, log=print, extra: int = 0) -> tuple:
    """(файлы {путь от docs/plany/xgb/tik: текст}, строки POPYTKI)."""
    pop, R = state(ctx, log)
    Tg, cs, G = M.load_targets(ctx.tseli), T.cands(R), G0.load(ctx)
    pics, t0, t0p = C.views(R, Tg, G, cs), t0_dev(ctx), C.t0_pic(R, Tg, cs)
    rounds = K.rounds(pop, cs, Tg)
    files = {"OTCHET_TIK.md": MD.report(pics, cs, Tg, G, counts(ctx, pop, extra), t0, t0p, rounds), "svodka/VYBOR.csv": C.vybor(pics),
             "svodka/OBSHCHAYA.csv": C.obshchaya(pics, G, Tg, t0, t0p), "svodka/VSE_PARY.csv": C.vse_pary(R, Tg, cs),
             "svodka/TIKERY.csv": C.tikery(pics, G), "svodka/PO_GODAM.csv": C.po_godam(pics),
             "svodka/KRUGI.csv": T.to_csv(K.CSV_HEAD, K.table_rows(rounds, Tg))}  # полная таблица «ход по кругам» (в отчёте — узкая)
    krug = {(r["stupen"], r["forma"]): int(r["krug"]) for r in pop}
    for k in sorted(set(krug.values())):
        if (ctx.krug_dir(k) / "STUPENI.csv").exists():  # графы X-012 — в уже существующие STUPENI.csv кругов (круг k = пары с кругом ≤ k)
            files[f"krug_{k}/STUPENI.csv"] = T.stupeni({key: v for key, v in R.items() if krug[key] <= k}, Tg)
    return files, pop


def run(ctx: P.Ctx, check: bool = False, log=print) -> int:
    pop0 = P.read_table(ctx.popytki)
    files, pop = build(ctx, log, 0 if check else len(pop0))
    if check:
        bad = [n for n, text in files.items() if not (ctx.doc / n).exists() or (ctx.doc / n).read_text(encoding="utf-8") != text]
        log("расхождение: " + ", ".join(bad) if bad else f"сверка: {len(files)} файлов совпали")
        return 1 if bad else 0
    for name, text in files.items():
        (ctx.doc / name).parent.mkdir(parents=True, exist_ok=True)
        (ctx.doc / name).write_text(text, encoding="utf-8")
    stamp = f"{ctx.now():{P.FMT}}"
    P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, [{"data_vremya": stamp, "krug": r["krug"], "stupen": r["stupen"], "forma": r["forma"],
                                                      "okna_otkryty": P.OPENED, "reshenie_vladeltsa": NOTE, "primechanie": "повторный просмотр"} for r in pop])
    log(f"попыток добавлено 0, повторных просмотров {len(pop)}; записано {len(files)} файлов")
    return 0


def main(argv: list) -> int:
    """argv — без `--svodka`; допустим только `--check`."""
    if any(a != "--check" for a in argv):
        print("ОТКАЗ: для --svodka допустим только --check")
        return 2
    register_all()
    try:
        return run(P.Ctx(), check="--check" in argv)
    except (Refusal, ValueError) as e:
        print(f"ОТКАЗ: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
