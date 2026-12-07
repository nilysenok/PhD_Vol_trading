"""ЕДИНАЯ команда отчёта и открытия круга на новой опоре (лист К9-Л3). Круг управляется файлами `krug_N/KANDIDATY.csv` и `krug_N/CELI_KN.csv` (`st30_kandidaty`), правило — `st30_pravilo.RULES[N]`.

  python3 -m models_v2.gl3v.xgbtik.st30_run --suho --krug N                 только dev: готовность ячеек и форм, формат файлов, цели; отказ с перечнем неготового
  python3 -m models_v2.gl3v.xgbtik.st30_run --otkryt --krug N --da "<решение с датой>"   ТОЛЬКО по команде: все проверки — ДО первой записи; затем попытки, full (А и Б) и 2019, выбор, файлы
  python3 -m models_v2.gl3v.xgbtik.st30_run --peresobrat --krug N          пересборка по уже открытым парам (без новых попыток; строка в PROSMOTRY.csv)
  python3 -m models_v2.gl3v.xgbtik.st30_run --check --krug N               пересборка без записи, побайтная сверка файлов круга
  python3 -m models_v2.gl3v.xgbtik.st30_run --kandidaty-k8 | --kandidaty-k8-check   файл кандидатов круга 8 (запись / сверка)

Попытка — пара (ступень, форма), впервые открытая на full и 2019 (`otchet_popytki`): номер — нарастающий итог от числа строк POPYTKI.csv. Отказ (`Refusal`) наступает до записи попыток и просмотров.
Круг 9: `krug_9/KANDIDATY.csv` (формы q — `G0`) принимается без правок кода, когда есть `st29_stages.API30` (см. `st30_reestr`, журнал листа).
"""
from __future__ import annotations

import argparse
import re
import sys

from . import otchet_metrika as M, otchet_popytki as P, st14_forms, st22_stages, st30_kandidaty as K, st30_metrika as MT, st30_pravilo as R, st30_reestr as RE, st30_report as O
from . import st36_kandidaty as K36
from .st30_kandidaty import Refusal

DA_RE = re.compile(r"\d{2}\.\d{2}\.\d{4}")


def register_all_packages(krug: int | None = None) -> None:
    """Пакеты — в реестр; регистрация ступеней процесса; формы — ПОСЛЕДНИМИ (любая `register` сбрасывает список форм)."""
    RE.load_all(krug)
    for p in RE.PACKAGES.values():
        p.register()
    st14_forms.enable()


def load_circle(ctx: P.Ctx, krug: int) -> tuple:
    """(кандидаты, цели): формат, роли, горизонты, правило круга, цели = TSELI.csv. Ячеек не касается."""
    d = ctx.krug_dir(krug)
    cands = K.read_candidates(d / "KANDIDATY.csv")
    stages = {s: v for p in RE.PACKAGES.values() for s, v in p.stages.items()}
    K.validate(cands, krug, stages)
    K.check_fixed_opora(cands, K.opora_of_circle(d, krug))
    if R.RULES[krug].get("k11"):
        K36.check_vybor(cands)
    goals = K.read_goals(d / f"CELI_K{krug}.csv")
    K.check_goals(goals, M.load_targets(ctx.tseli))
    return cands, goals


def harj_checked(cands: list, goals: dict) -> dict:
    """Ряды HAR-J K14 (читаются ДО записи): М17 full в чтении А = опубликованные 0,4825 / 0,7296 / 0,9014 до 4 знаков, иначе Refusal."""
    ref = MT.harj_ref(RE.package_of(cands[0]["stupen"]))
    bad = [h for h in ref if round(ref[h]["full_a"], 4) != round(goals[("harj_k14_full", h)], 4)]
    if bad:
        raise Refusal(f"ряд K14: М17 full (чтение А) не равен {[goals[('harj_k14_full', h)] for h in bad]} на h{bad}")
    return ref


def dry_files(ctx: P.Ctx, krug: int, cands: list, goals: dict, dev: list, harj: dict, cnt: dict) -> None:
    """Пробная сборка файлов на числах dev вместо full (без чтения full): формат таблиц, правило, пути — отказ ДО записи."""
    rows = [{**r, "full_a": r["dev"], "full_b": r["dev"], "t19": r["dev"], "n_a": 0, "n_b": 0} for r in dev]
    build(ctx, krug, rows, goals, harj, cnt)


def build(ctx: P.Ctx, krug: int, rows: list, goals: dict, harj: dict, cnt: dict) -> dict:
    dev_k14 = {h: harj[h]["dev"] for h in harj}
    rows = R.mark(rows, goals)
    chosen = R.choose(rows, krug, goals, dev_k14, opora=K.opora_of_circle(ctx.krug_dir(krug), krug))
    stage_hs = {s: RE.hs_of(s) for s in {r["stupen"] for r in rows}}
    return O.build(krug, rows, chosen, harj, goals, cnt, ctx.doc / "krug_8" / "STARAYA_OPORA_DVA_CHTENIYA.csv", dev_k14, stage_hs, umolch=O.umolch_of(ctx.krug_dir(krug) / "UMOLCHANIYA.md"))


def preflight(ctx: P.Ctx, krug: int, with_full: bool) -> dict:
    """Все проверки, которые могут отказать, — до записи. Возвращает контекст команды (кандидаты, цели, строки dev, ряд K14, формы ступеней, строки full)."""
    cands, goals = load_circle(ctx, krug)
    bad = MT.not_ready(cands)
    if bad:
        raise Refusal("не готово: " + "; ".join(bad) + "; попытки и просмотры не записаны, full не читался")
    forms = MT.stage_forms(cands)
    harj = harj_checked(cands, goals)
    dev = MT.dev_rows(cands)
    store = MT.preload(cands, "full") if with_full else {}
    return {"cands": cands, "goals": goals, "harj": harj, "forms": forms, "dev": dev, "store": store}


def suho(ctx: P.Ctx, krug: int, log=print) -> int:
    """Только dev: те же проверки готовности и форм, что у открытия; печатает dev лучшей формы каждой ступени и h. Ничего не пишет."""
    try:
        c = preflight(ctx, krug, with_full=False)
        dry_files(ctx, krug, c["cands"], c["goals"], c["dev"], c["harj"], P.counts(ctx, krug))
    except (Refusal, RE.Unknown, ValueError, KeyError, FileNotFoundError) as e:
        log(f"сухая проверка: ОТКАЗ: {e}")
        return 2
    best = {}
    for r in c["dev"]:
        k = (r["stupen"], r["h"])
        best[k] = min(best.get(k, r), r, key=lambda x: x["dev"])
    for (s, h), r in sorted(best.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        log(f"{s:14s} h{h:<2d} {r['forma']:6s} dev {r['dev']:.4f}")
    log("; ".join(f"K14 h{h}: полное окно (А) {c['harj'][h]['full_a']:.4f}" for h in c["harj"]))
    log(f"сухая проверка: ошибок нет; ступеней {len(c['forms'])}, пар (ступень, форма) {sum(len(f) for f in c['forms'].values())}")
    return 0


def pairs_of(forms: dict) -> list:
    return [(s, f) for s, fs in forms.items() for f in fs]


def register_attempts(ctx: P.Ctx, pairs: list, krug: int, da: str) -> tuple:
    """Новая пара — попытка (номер = число строк + 1), известная — повторный просмотр; только дополнение файлов."""
    seen = {(r["stupen"], r["forma"]) for r in P.read_table(ctx.popytki)}
    n0, stamp, (sha_in, sha_code) = len(P.read_table(ctx.popytki)), f"{ctx.now():{P.FMT}}", ctx.shas()
    new = [{"popytka": n0 + i + 1, "krug": krug, "stupen": s, "forma": f, "data_vremya": stamp, "okna_otkryty": P.OPENED, "sha_vhodov": sha_in, "sha_koda": sha_code, "reshenie_vladeltsa": da}
           for i, (s, f) in enumerate(p for p in pairs if p not in seen)]
    rep = [{"data_vremya": stamp, "krug": krug, "stupen": s, "forma": f, "okna_otkryty": P.OPENED, "reshenie_vladeltsa": da, "primechanie": "повторный просмотр"} for s, f in pairs if (s, f) in seen]
    if new:
        P.append_rows(ctx.popytki, P.POPYTKI_HEAD, new)
    if rep:
        P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, rep)
    return new, rep


def files_after_open(ctx: P.Ctx, krug: int, c: dict) -> dict:
    rows = MT.full_rows(c["cands"], c["store"])
    dev_now, drift = {(r["stupen"], r["h"], r["forma"]): r["dev"] for r in c["dev"]}, []
    for r in rows:
        if abs(r["dev"] - dev_now[(r["stupen"], r["h"], r["forma"])]) > 1e-12:
            drift.append((r["stupen"], r["h"], r["forma"]))
    if drift:
        raise ValueError(f"dev окна full не равен dev окна dev у {drift[:3]}")
    return build(ctx, krug, rows, c["goals"], c["harj"], P.counts(ctx, krug))


def write_files(ctx: P.Ctx, krug: int, files: dict, log) -> None:
    out = ctx.krug_dir(krug)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    log(f"записано {len(files)} файлов в {out}")


def otkryt(ctx: P.Ctx, krug: int, da: str, log=print) -> int:
    """Открытие: проверки (в т. ч. пробная сборка) → запись попыток → чтение full (А и Б) и 2019 → выбор → файлы круга."""
    if not DA_RE.search(da or ""):
        raise Refusal("нет строки решения владельца с датой (ДД.ММ.ГГГГ) в --da")
    c = preflight(ctx, krug, with_full=True)
    dry_files(ctx, krug, c["cands"], c["goals"], c["dev"], c["harj"], P.counts(ctx, krug))
    new, rep = register_attempts(ctx, pairs_of(c["forms"]), krug, da)  # ПЕРВАЯ запись
    log(f"попыток добавлено {len(new)}" + (f" (№ {new[0]['popytka']}–{new[-1]['popytka']})" if new else "") + f", повторных просмотров {len(rep)}")
    write_files(ctx, krug, files_after_open(ctx, krug, c), log)
    return 0


def opened_or_refuse(ctx: P.Ctx, pairs: list) -> None:
    seen = {(r["stupen"], r["forma"]) for r in P.read_table(ctx.popytki)}
    miss = [p for p in pairs if p not in seen]
    if miss:
        raise Refusal(f"пары не открыты в POPYTKI.csv: {miss[:4]}{'…' if len(miss) > 4 else ''} ({len(miss)}); --peresobrat и --check новых попыток не открывают")


def peresobrat(ctx: P.Ctx, krug: int, log=print) -> int:
    c = preflight(ctx, krug, with_full=True)
    opened_or_refuse(ctx, pairs_of(c["forms"]))
    dry_files(ctx, krug, c["cands"], c["goals"], c["dev"], c["harj"], P.counts(ctx, krug))
    rep = [{"data_vremya": f"{ctx.now():{P.FMT}}", "krug": krug, "stupen": s, "forma": f, "okna_otkryty": P.OPENED, "primechanie": "повторный просмотр",
            "reshenie_vladeltsa": "пересборка отчёта по уже открытым парам (--peresobrat), новых попыток нет"} for s, f in pairs_of(c["forms"])]
    P.append_rows(ctx.prosmotry, P.PROSMOTRY_HEAD, rep)
    log(f"попыток добавлено 0, повторных просмотров {len(rep)}")
    write_files(ctx, krug, files_after_open(ctx, krug, c), log)
    return 0


def check(ctx: P.Ctx, krug: int, log=print) -> int:
    c = preflight(ctx, krug, with_full=True)
    opened_or_refuse(ctx, pairs_of(c["forms"]))
    files = files_after_open(ctx, krug, c)
    bad = [n for n, t in files.items() if not (ctx.krug_dir(krug) / n).exists() or (ctx.krug_dir(krug) / n).read_text(encoding="utf-8") != t]
    log("расхождение: " + ", ".join(bad) if bad else f"сверка: {len(files)} файла совпали")
    return 1 if bad else 0


def kandidaty_k8(ctx: P.Ctx, only_check: bool, log=print) -> int:
    path, text = ctx.krug_dir(8) / "KANDIDATY.csv", K.csv_text(K.candidates_k8())
    if only_check:
        ok = path.exists() and path.read_text(encoding="utf-8") == text
        log(f"KANDIDATY.csv {'совпал' if ok else 'РАСХОДИТСЯ'}; строк {len(K.candidates_k8())}")
        return 0 if ok else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    log(f"записано {len(K.candidates_k8())} строк в {path}")
    return 0


def kandidaty(ctx: P.Ctx, krug: int, only_check: bool, log=print) -> int:
    """Файл кандидатов круга 8, 9 или 10 (`krug_N/KANDIDATY.csv`): запись или сверка. У круга 10 опора o* — из `OPORY_K10_dev.csv` (нет файла — Refusal)."""
    if krug == 8:
        rows = K.candidates_k8()
    elif krug == 9:
        rows = K.candidates_k9()
    elif krug == 11:
        rows = K36.candidates_k11()
    else:
        rows = K.candidates_k10(K.opora_of_circle(ctx.krug_dir(krug), krug))
    path, text = ctx.krug_dir(krug) / "KANDIDATY.csv", K.csv_text(rows)
    if only_check:
        ok = path.exists() and path.read_text(encoding="utf-8") == text
        log(f"KANDIDATY.csv {'совпал' if ok else 'РАСХОДИТСЯ'}; строк {len(rows)}")
        return 0 if ok else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    log(f"записано {len(rows)} строк в {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    flags = ("suho", "otkryt", "peresobrat", "check") + tuple(f"kandidaty-k{n}{s}" for n in (8, 9, 10, 11) for s in ("", "-check"))
    for k in flags:
        g.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--krug", type=int)
    ap.add_argument("--da", default="")
    a = ap.parse_args(argv)
    ctx = P.Ctx()
    try:
        for n in (8, 9, 10, 11):
            if getattr(a, f"kandidaty_k{n}") or getattr(a, f"kandidaty_k{n}_check"):
                return kandidaty(ctx, n, getattr(a, f"kandidaty_k{n}_check"))
        if a.krug is None:
            raise Refusal("нужен --krug N")
        with st22_stages.restored():
            register_all_packages(a.krug)
            if a.suho:
                return suho(ctx, a.krug)
            return otkryt(ctx, a.krug, a.da) if a.otkryt else peresobrat(ctx, a.krug) if a.peresobrat else check(ctx, a.krug)
    except (Refusal, RE.Unknown, ValueError, KeyError, FileNotFoundError) as e:
        print(f"ОТКАЗ: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
