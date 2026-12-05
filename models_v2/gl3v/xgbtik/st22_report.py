"""Отчёт круга 7 (лист Л8): `STUPENI.csv`, `VYBOR.csv`, `OTCHET_KRUG_N.md` по парам из POPYTKI.csv (круг ≤ N), h5 и h22 (правило — `st22_pravilo`).

Числа пары — функции прежнего отчёта (`otchet_metrika.read_rows`, `pair_metrics`), читатель слоёв st16 включён обёрткой (`st22_read`). Пара читается только на тех горизонтах, где у ступени
есть ячейки (`st22_stages.hs_of`); h1 — только строка «прежняя версия» (Т12-18гп12 · Т2с30, не пересчитывается; нет в POPYTKI.csv — «нет»). p — тест Диболда–Мариано `sravn_core.compare`
против ряда HAR-J K11.Jl15, как в `sravn_harj/SRAVNENIE.md` (окно full), только для выбранной пары каждого горизонта. Метка времени в файлы не пишется (`--check` сверяет побайтно).
"""
from __future__ import annotations

from . import ocenka, otchet_metrika as M, otchet_popytki as P, sravn_core as C, sravn_data as D, sravn_md as SM, st22_pravilo as R, st22_stages as S
from .consts import STAGES
from .otchet_tablicy import num, to_csv

PREV_H1 = ("T12_18gp12", "T2c30")  # h1 круга 7: прежняя версия, не пересчитывается
HEAD = ["stupen", "forma", "h", "M17_dev", "M17_full", "M17_2019", "otnoshenie_full_k_HARJ_pct", "raznica_pct", "planka", "dopusk", "prichina_otkaza", "spravka"]


def load_harj(h: int):
    """Ряд HAR-J K11.Jl15 (sha256 сверяется); подменяется в тестах."""
    return D.load_harj(h)


def evaluate7(stages: list, root, log, forms_by_stage: dict) -> dict:
    """{(ступень, форма): {h: метрики}} только по горизонтам ступени; неготовая ступень — ValueError."""
    res: dict = {}
    for st in stages:
        forms = forms_by_stage[st]
        for h in S.hs_of(st):
            rows = M.read_rows(st, h, root, strict="T2v" in forms)
            if rows is None:
                raise ValueError(f"{st} h{h}: ячейки не готовы (или остатки Т2в, если пара (ступень, T2v) открыта)")
            for f, m in M.pair_metrics(rows, forms).items():
                res.setdefault((st, f), {})[h] = m
            log(f"{st} h{h}: посчитано")
    return res


def rows7(res: dict, goals: dict) -> list:
    """Строки по парам и горизонтам: метрики, отношение к HAR-J, планка, допуск; порядок — как ступени в реестре, затем формы."""
    names = list(STAGES)
    out = []
    for (st, f) in sorted(res, key=lambda k: (names.index(k[0]), ocenka.FORMS.index(k[1]))):
        for h in sorted(res[(st, f)]):
            m = res[(st, f)][h]
            inside = h in R.HS  # h1 (сверка IRAO) — числа без правила круга 7
            ok, why = R.dopusk(h, m["full"], m["t19"], goals) if inside else (False, "h1: вне правила круга 7")
            out.append({"stupen": st, "forma": f, "h": h, "dev": m["dev"], "full": m["full"], "t19": m["t19"], "otn": R.otnoshenie_pct(h, m["full"]) if inside else float("nan"),
                        "planka": R.planka(h, m["full"]) if inside else "", "dopusk": ok, "why": why, "spravka": S.is_ref(st)})
    return out


def stupeni_csv(rows: list) -> str:
    return to_csv(HEAD, [[r["stupen"], r["forma"], r["h"], num(r["dev"]), num(r["full"]), num(r["t19"]), num(r["otn"], 2), num(r["otn"] - 100.0, 2), r["planka"],
                          "да" if r["dopusk"] else "нет", r["why"], "да" if r["spravka"] else ""] for r in rows])


def vybor_csv(rows: list, chosen: dict) -> str:
    out = []
    for h in R.HS:
        c, hr = chosen[h], [r for r in rows if r["h"] == h]
        n_ok = sum(r["dopusk"] and not r["spravka"] for r in hr)
        base = [h, len(hr), n_ok]
        out.append(base + (["vybrana", c["stupen"], c["forma"], num(c["dev"]), num(c["full"]), num(c["t19"]), num(c["otn"], 2), c["planka"]] if c else ["net_dopushchennyh", "", "", "", "", "", "", ""]))
    return to_csv(["h", "otkryto_par", "dopushcheno_ne_spravok", "status", "stupen", "forma", "M17_dev", "M17_full", "M17_2019", "otnoshenie_full_k_HARJ_pct", "planka"], out)


def series_x(stage: str, form: str, h: int, root):
    """Ряд пары для сравнения с HAR-J (как `sravn_data.load_xgb`): ticker, date, rv, f, tp, loss."""
    rows = M.read_rows(stage, h, root, strict=form == "T2v")
    fr = ocenka.form_frames(rows)[form]
    out = fr[["ticker", "date", "rv", "f"]].copy()
    out["tp"] = rows["tdate"].to_numpy()
    out["loss"] = D._loss(out["rv"], out["f"])
    return out.reset_index(drop=True)


def p_two(c: dict, root) -> tuple:
    """(p DM двусторонний, М17 HAR-J на общих строках) выбранной пары; ряд HAR-J — `load_harj`."""
    cmp = C.compare(series_x(c["stupen"], c["forma"], c["h"], root), load_harj(c["h"]), c["h"])["windows"]["full"]
    return cmp["p_two"], cmp["m17_h"]


def prev_h1(pop: list, root, goals: dict) -> dict | None:
    """Числа прежней версии h1 (full, 2019) из ячеек; пары нет в POPYTKI.csv (круг ≤ N) — None."""
    if not any((r["stupen"], r["forma"]) == PREV_H1 for r in pop):
        return None
    m = M.pair_metrics(M.read_rows(PREV_H1[0], 1, root, strict=PREV_H1[1] == "T2v"), [PREV_H1[1]])[PREV_H1[1]]
    return {"full": m["full"], "t19": m["t19"]}


def md_text(krug: int, rows: list, chosen: dict, ps: dict, h1: dict | None, goals: dict, cnt: dict) -> str:
    t1 = ["| h | XGBoost | HAR-J | разница, % | p |", "|---|---|---|---|---|"]
    for h in R.HS:
        c = chosen[h]
        t1.append(f"| {h} | {num(c['full'])} | {num(R.HARJ[h])} | {num(c['otn'] - 100.0, 2)} | {SM.fp(ps[h][0])} |" if c else f"| {h} | нет допущенных пар | | | |")
    t6 = ["| h | версия | full | цель | 2019 | цель |", "|---|---|---|---|---|---|",
          f"| 1 | {PREV_H1[0]} · {PREV_H1[1]} (прежняя, не пересчитывалась) | " + (f"{num(h1['full'])} | {num(goals[('full', 1)])} | {num(h1['t19'])} | {num(goals[('test2019', 1)])} |" if h1 else "нет в POPYTKI.csv | | | |")]
    t6 += [f"| {h} | {c['stupen']} · {c['forma']} | {num(c['full'])} | {num(goals[('full', h)])} | {num(c['t19'])} | {num(goals[('test2019', h)])} |" if c else f"| {h} | нет допущенных пар | | | | |" for h in R.HS for c in [chosen[h]]]
    top = []
    for h in R.HS:
        ok = sorted((r for r in rows if r["h"] == h and r["dopusk"] and not r["spravka"]), key=lambda r: (r["dev"], r["stupen"], r["forma"]))[:10]
        top += [f"### h{h}: допущенные пары по М17 dev (первые 10 из {len([r for r in rows if r['h'] == h and r['dopusk'] and not r['spravka']])}; все — `STUPENI.csv`)", "",
                "| ступень | форма | dev | full | 2019 | к HAR-J, % | планка |", "|---|---|---|---|---|---|---|"]
        top += [f"| {r['stupen']} | {r['forma']} | {num(r['dev'])} | {num(r['full'])} | {num(r['t19'])} | {num(r['otn'], 2)} | {r['planka']} |" for r in ok] + [""]
    stop = all(chosen[h] and chosen[h]["planka"] in ("3 %", "4 %") for h in R.HS)
    ver = "\n".join(f"- h{h}: {chosen[h]['stupen']} · {chosen[h]['forma']} (dev {num(chosen[h]['dev'])}); цель владельца {num(R.CELI_VLADELTSA[h], 3)}; HAR-J на общих строках с рядом {num(ps[h][1])}" if chosen[h]
                    else f"- h{h}: нет допущенных пар" for h in R.HS)
    return "\n\n".join([
        f"# Круг {krug} XGBoost по тикерам (h5, h22): отчёт\n\nСтатус: разработка и тест 2019–2025 по правилу круга 7 (запись X-021); числа full и 2019 — потолок: выбор по dev среди допущенных, "
        f"но открыто пар {len({(r['stupen'], r['forma']) for r in rows})}; поправка на число попыток не применена. Мера — М17 full (строгое окно) / HAR-J K11.Jl15.",
        "\n".join(t1), ver, "Шесть чисел против целей (h1 — прежняя версия):\n\n" + "\n".join(t6),
        f"Попыток (пар, открытых на full и 2019): {cnt['popytki']}; повторных просмотров: {cnt['povtory']}; запусков открытия: {cnt['zapuski']}.",
        f"Остановка круга (п. 4 блока: выбранные пары обоих горизонтов берут планку 3 %): {'да' if stop else 'нет'}.",
        "\n".join(top)]) + "\n"


def build7(ctx: P.Ctx, krug: int, log=print) -> dict:
    """{имя файла: текст} круга: пары POPYTKI.csv (круг ≤ N), h5 / h22. Нет попыток или ряда HAR-J — отказ без записи."""
    from .otchet_run import Refusal, unknown_stages
    unknown_stages(ctx, krug)
    cnt = P.counts(ctx, krug)
    if not cnt["stupeni"]:
        raise Refusal(f"в {ctx.popytki.name} нет попыток круга ≤ {krug}")
    goals = M.load_targets(ctx.tseli)
    forms = {s: [f for f in M.FORMS if any(r["stupen"] == s and r["forma"] == f for r in cnt["pop"])] for s in cnt["stupeni"]}
    bad = S.unready_pairs([(s, f) for s in forms for f in forms[s]], ctx.cells)
    if bad:
        raise Refusal(f"прогноз формы не готов у {bad} (слой — нет столбца f_<форма>; прочие — нет остатков Т2в); full не открыт")
    rows = rows7(evaluate7(cnt["stupeni"], ctx.cells, log, forms), goals)
    chosen = R.choose(rows)
    ps = {h: p_two(chosen[h], ctx.cells) if chosen[h] else (float("nan"), float("nan")) for h in R.HS}
    return {"STUPENI.csv": stupeni_csv(rows), "VYBOR.csv": vybor_csv(rows, chosen),
            f"OTCHET_KRUG_{krug}.md": md_text(krug, rows, chosen, ps, prev_h1(cnt["pop"], ctx.cells, goals), goals, cnt)}
