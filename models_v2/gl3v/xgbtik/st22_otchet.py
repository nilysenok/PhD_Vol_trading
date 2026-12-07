"""ЕДИНАЯ команда отчёта и открытия full круга 7 (лист Л8): все ступени прежних кругов и пакетов st15–st21, h5 и h22, правило круга 7 (`st22_pravilo`).

  python3 -m models_v2.gl3v.xgbtik.st22_otchet --otkryt --stupeni A,B [--formy T2c30,T2v,…] --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде; full и 2019)
  python3 -m models_v2.gl3v.xgbtik.st22_otchet --check --krug N          (пересборка без записи, сверка с krug_N/)
  python3 -m models_v2.gl3v.xgbtik.st22_otchet --peresobrat --krug N     (пары только из POPYTKI.csv; новых попыток нет; «повторный просмотр»)
  python3 -m models_v2.gl3v.xgbtik.st22_otchet --svodka [--check]        (прежняя сводка по парам круга ≤ 6 — файлы `svodka/*`, `OTCHET_TIK.md` не меняются; плюс файлы круга ≥ 7)

Без `--formy` открываются все определённые у ступени формы из одиннадцати (пропущенные — строкой в выводе); `--formy` с формой, не определённой у ступени (слои st16 без столбца f_<форма>;
Т2в без остатков валидации), — отказ ДО записи попыток. Пакеты st15–st21 подключаются таблицей `st22_stages.NEW_PACKAGES` (нет модуля — пропуск). Слои st16 читает `st22_read`.
Реестры и формы процесса после команды возвращаются как были. `--suhoj` не поддерживается (dev — `OCENKA_dev_L*.csv`). Прежние `st14_otchet --svodka --check` остаётся зелёной, пока в POPYTKI.csv нет круга ≥ 7;
после открытия круга 7 сводку сверять этой командой.
"""
from __future__ import annotations

import sys
from contextlib import ExitStack
from unittest import mock

from . import otchet_odnost, otchet_popytki as P, otchet_run, otchet_svodka, sravn_core as C, st9_otchet, st13_otchet, st14_otchet, st22_read, st22_report as RP, st22_reshenie as RZ, st22_stages as S
from .st22_pravilo import HS

FIRST_KRUG = 7
NOTE = "сводка круга 7 (--svodka), новых попыток нет"


def st22_register_all() -> None:
    """Регистратор обёртки (имя `stNN_register_all` ищет страж `test_gl3v_xgbtik_st14_reestr.newest_wrapper`): ступени всех пакетов и одиннадцать форм."""
    S.register_all()


def precheck_recorded(ctx, krug: int, planned=()) -> None:
    """Отказ ДО любой записи (POPYTKI.csv, PROSMOTRY.csv), если прогноз формы не готов у уже записанной пары круга ≤ N или у планируемой: тот же предикат, что у `RP.build7`.
    Баг 05.12.2026 20:04: отказ `build7` наступал после записи 242 попыток."""
    RZ.precheck(ctx.krug_dir(krug) / RZ.FILE, P.counts(ctx, krug)["pop"])  # решение владельца (X-025): файл и открытость пары
    pairs = [(r["stupen"], r["forma"]) for r in P.counts(ctx, krug)["pop"]] + list(planned)
    bad = S.unready_pairs(pairs, ctx.cells)
    if bad:
        raise otchet_run.Refusal(f"прогноз формы не готов у {bad} (слой — нет столбца f_<форма>; прочие — нет остатков Т2в); попытки и просмотры не записаны, full не открыт")


def make_register(formy):
    """Замена `otchet_popytki.register`: формы каждой ступени — `--formy` или определённые у ступени; неопределённая форма — отказ до записи; новая пара — попытка, старая — повторный просмотр."""
    def register(ctx, stages, krug, da):
        plan, skipped = {}, []
        for s in stages:
            ok = S.forms_of(s, ctx.cells)
            bad = [f for f in (formy or ()) if f not in ok]
            if bad:
                raise otchet_run.Refusal(f"ступень {s}: формы {bad} не определены (слой без столбца или нет остатков Т2в); попытки не записаны, прогнозы не читались")
            plan[s] = tuple(formy) if formy else ok
            skipped += [] if formy else [f"{s}·{f}" for f in S.FORMS11 if f not in plan[s]]  # с --formy не названное не «пропущено», а не запрошено
        precheck_recorded(ctx, krug, [(s, f) for s, forms in plan.items() for f in forms])
        if skipped:
            print("не открываются (форма не определена у ступени): " + ", ".join(skipped))
        seen = {(r["stupen"], r["forma"]) for r in P.read_table(ctx.popytki)}
        stamp, (sha_in, sha_code) = f"{ctx.now():{P.FMT}}", ctx.shas()
        new, rep = [], []
        for s, forms in plan.items():
            for f in forms:
                if (s, f) in seen:
                    rep.append({"data_vremya": stamp, "krug": krug, "stupen": s, "forma": f, "okna_otkryty": P.OPENED, "reshenie_vladeltsa": da, "primechanie": "повторный просмотр"})
                else:
                    new.append({"popytka": len(P.read_table(ctx.popytki)) + len(new) + 1, "krug": krug, "stupen": s, "forma": f, "data_vremya": stamp, "okna_otkryty": P.OPENED,
                                "sha_vhodov": sha_in, "sha_koda": sha_code, "reshenie_vladeltsa": da})
        if new:
            P.append_rows(ctx.popytki, P.POPYTKI_HEAD, new)
        if rep:
            P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, rep)
        return new, rep
    return register


def harj_precheck() -> None:
    """Ряды HAR-J читаются (sha256 сверен) ДО записи попыток: иначе отказ после записи."""
    for h in (1, *HS):  # h1 — для таблицы «без 2022 года» (решение владельца X-025)
        RP.load_harj(h)


def run_krug(argv: list, formy) -> int:
    """`otchet_run.main` с подменами круга 7 (build / ready / register) на время команды."""
    with ExitStack() as st:
        for obj, name, val in ((otchet_run, "build", RP.build7), (P, "ready", S.ready7), (P, "register", make_register(formy))):
            st.enter_context(mock.patch.object(obj, name, val))
        harj_precheck()
        if "--peresobrat" in argv and "--krug" in argv[:-1] and argv[argv.index("--krug") + 1].isdigit():  # `otchet_run.peresobrat` пишет PROSMOTRY.csv до `build`
            ctx, krug = P.Ctx(), int(argv[argv.index("--krug") + 1])
            precheck_recorded(ctx, krug)
            if (ctx.krug_dir(krug) / RZ.FILE).exists():  # решение владельца (X-025): пробная сборка без записи — отказ наступает до строк в PROSMOTRY.csv
                RP.build7(ctx, krug, log=lambda *_: None)
        return otchet_run.main(argv)


def old_svodka(rest: list) -> int:
    """Прежняя сводка (X-012 / X-019) по парам круга < 7: файлы `svodka/*`, `OTCHET_TIK.md` — те же, что давала `st14_otchet --svodka`."""
    read0 = P.read_table

    def read_table(path):
        rows = read0(path)
        return [r for r in rows if int(r["krug"]) < FIRST_KRUG] if path.name == "POPYTKI.csv" else rows

    with S.restored(), mock.patch.object(P, "read_table", read_table), mock.patch.object(otchet_svodka, "register_all", st14_otchet.st14_register_all), \
            mock.patch.object(otchet_odnost, "note", st13_otchet._note):
        return otchet_svodka.main(rest)


def new_svodka(check: bool) -> int:
    """Файлы круга (наибольший круг POPYTKI.csv ≥ 7): строятся заново; `--check` сверяет, иначе — запись и повторные просмотры пар круга ≥ 7."""
    ctx = P.Ctx()
    pairs = [r for r in P.read_table(ctx.popytki) if int(r["krug"]) >= FIRST_KRUG]
    if not pairs:
        print(f"пар круга ≥ {FIRST_KRUG} в POPYTKI.csv нет: файлы круга не строятся")
        return 0
    krug = max(int(r["krug"]) for r in pairs)
    with S.restored(), mock.patch.object(P, "ready", S.ready7):
        S.register_all()
        harj_precheck()
        precheck_recorded(ctx, krug)  # до записи просмотров
    if not check:
        P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, [{"data_vremya": f"{ctx.now():{P.FMT}}", "krug": r["krug"], "stupen": r["stupen"], "forma": r["forma"], "okna_otkryty": P.OPENED,
                                                         "reshenie_vladeltsa": NOTE, "primechanie": "повторный просмотр"} for r in pairs])
    with S.restored(), mock.patch.object(P, "ready", S.ready7):
        S.register_all()
        with st22_read.layered_reader():
            harj_precheck()
            files = RP.build7(ctx, krug)
    out = ctx.krug_dir(krug)
    if check:
        bad = [n for n, t in files.items() if not (out / n).exists() or (out / n).read_text(encoding="utf-8") != t]
        print("расхождение: " + ", ".join(bad) if bad else f"сверка круга {krug}: {len(files)} файлов совпали")
        return 1 if bad else 0
    out.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (out / n).write_text(t, encoding="utf-8")
    print(f"повторных просмотров {len(pairs)}; записано {len(files)} файлов в {out}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if "--suhoj" in argv:
            raise st9_otchet.BadArgs("--suhoj не поддерживается; dev-оценка — OCENKA_dev_L*.csv листов")
        if "--svodka" in argv:
            rest = [a for a in argv if a != "--svodka"]
            if any(a != "--check" for a in rest):
                raise st9_otchet.BadArgs("для --svodka допустим только --check")
            return max(old_svodka(rest), new_svodka("--check" in rest))
        argv, formy = st14_otchet.take_formy(argv)
        with S.restored():
            S.register_all()
            with st22_read.layered_reader():
                return run_krug(argv, formy)
    except st9_otchet.BadArgs as e:
        print(f"ОТКАЗ: {e}")
        return 2
    except (C.Refusal, otchet_run.Refusal) as e:
        print(f"ОТКАЗ: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
