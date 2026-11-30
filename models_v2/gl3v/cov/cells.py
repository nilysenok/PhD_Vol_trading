"""Главная таблица 12 ячеек (Ж-314 п. 18): цель, лучшая / простая / рекомендованная QLIKE, S по (42), статусы п. 4.1, статистика, гибрид по (47)."""

from __future__ import annotations

from dataclasses import dataclass

from . import cur, fin, src

S_LIMIT = 10.0  # (42): S > 10 % — обязательна проверка простоты
SHEETS = {"HAR-J": "листы Р4-T1S, Р5-HJS4 (скачки, (101), (107))", "XGBoost": "лист Р4-T23S", "LightGBM": "лист Р4-T23S"}  # S > 10 %: проверка продолжается по (50)
STATUS = ("цель не достигнута", "цель численно достигнута", "цель существенно превышена", "горизонт окончательно принят")


@dataclass(frozen=True)
class Cell:
    model: str
    h: int
    target: float
    best: float | None
    simple: float | None
    rec: float | None
    rec_id: str
    s: float | None
    status: str
    simp: str
    stat: str
    note: str
    achieved: bool
    confirmed: int  # основные сравнения со статусом «подтверждена» (гибрид против модели; у гибрида — сумма по трём)
    release: int = 0  # номер выпуска FIX из манифеста (Р7-SVOD10)
    rec_label: str = ""  # «текущая»: id и КЛ рекомендованной версии (у гибрида — канал блока `hybrid`)
    best_label: str = ""  # «лучшая»: id и КЛ точной версии (у гибрида — тот же канал: версия одна)
    printed: str = ""  # печатное число диссертации (табл. 3.7, full D1) — отдельный столбец, не М17


def s_pct(target: float, rec: float) -> float:
    return 100 * (target - rec) / target


def _find(vers: list, sid: str, kl: str, where: str) -> float:
    for v in vers:
        if v.get("series_id") == sid and v["kl"] == kl:
            return v["m17_full_cal"]
    raise SystemExit(f"ОТКАЗ: {where}: версия {sid}/{kl} из NI_FIX.csv не найдена в манифесте FIX")


def _versions(model: str, h: int, vers: list, ni: dict, goal: float) -> tuple:
    """(лучшая, простая, рекомендованная, id рекомендованной, текст проверки простоты): рекомендованная — по действующему FIX (толкование (68)), решение — по NI_FIX.csv (49)."""
    mine = [v for v in vers if v["model"] == model and v.get("series_id") != src.HARC_ID and not src.is_control(v)]  # контроль HAR-RV — не версия HAR-J (101)
    where = f"{model} h={h}"
    exact = [v for v in mine if v["role"] == "exact"]  # «лучшая» — роль «точная» манифеста, не минимум по всем строкам (Р7-SVOD10)
    if len(exact) != 1:
        raise SystemExit(f"ОТКАЗ: {where}: точных версий в манифесте {len(exact)}, нужна одна")
    best = exact[0]["m17_full_cal"]
    rec = [v for v in mine if v.get("recommended")]
    if len(rec) != 1:
        raise SystemExit(f"ОТКАЗ: {where}: рекомендованных версий в манифесте {len(rec)}, нужна одна")
    rec, r = rec[0], ni.get((h, model))
    fix_simple = [v["m17_full_cal"] for v in mine if v["role"] == "simple"]  # простая версия манифеста (HAR-J); у остальных ролей simple нет
    if r is not None and r["simple_id"]:
        simple = fix_simple[0] if fix_simple else _find(mine, r["simple_id"], r["simple_kl"], where)
        _find(mine, r["exact_id"], r["exact_kl"], where)  # решение (49) названо версиями, которых в манифесте нет, — отказ
        verdict = r["verdict"]
        if rec["series_id"] != (r["simple_id"] if r["accepted"] == "да" else r["exact_id"]):  # решение (49) названо иной версией, чем рекомендует FIX
            verdict += f"; рекомендована по действующему FIX (толкование (68)): {rec['series_id']} ({src.f4(rec['m17_full_cal'])}, S {s_pct(goal, rec['m17_full_cal']):.1f} %)"
        return best, simple, rec["m17_full_cal"], rec["series_id"], verdict
    return best, (fix_simple[0] if fix_simple else None), rec["m17_full_cal"], rec["series_id"], (r["verdict"] if r else "пары нет")


def _hybrid(root, h: int) -> tuple:
    """(М17 гибрида шкалы О, принятых ступеней, резерв-текст или '') — блок `hybrid` манифеста FIX R8 (толкование (114)); резерва нет."""
    return fin.hybrid_c4(root, h)


def build(root=src.ROOT) -> list:
    mf, ni = src.manifests(root), src.ni_fix(root)
    goals = {(r["модель"], int(r["h"])): float(r["цель Ж-312"]) for r in src.rows(root, f"{src.OT}/SVOD/TSELI.csv") if r["цель Ж-312"] != "—"}
    dm = fin.dm_main(root)
    ones, pr = cur.read(root), cur.printed(root)  # одно определение «текущая» (рекомендованная) и «лучшая» (точная) — Р7-SVOD10
    out = []
    for h in src.HS:
        for m in src.MODELS[:3]:
            o = ones[(m, h)]
            b, sm, rec, rid, verdict = _versions(m, h, mf[h], ni, goals[(m, h)])
            tg, s = goals[(m, h)], s_pct(goals[(m, h)], rec)
            status = STATUS[0] if rec > tg else STATUS[2] if s > S_LIMIT else STATUS[1]  # «окончательно принят» назначает status.py (п. 20, отложенная проверка)
            simp = verdict if verdict != "пары нет" and not verdict.startswith("пары нет") else ("обязательна, пары нет" if s > S_LIMIT else "не требуется (S ≤ 10 %)")
            if s > S_LIMIT:
                simp += f"; проверка по (50) выполнена: {SHEETS[m]}, толкование (55)"
            t, c = fin.dm_text(dm, m, h)
            out.append(Cell(m, h, tg, b, sm, rec, rid, s, status, simp, t + cur.against(dm, o), "", rec <= tg, c, o.release, o.cur.label, o.best.label, pr[(m, h)]))
    for h in src.HS:
        v, acc, res = _hybrid(root, h)
        b = fin.hybrid_block(root, h)
        tg = goals[("Гибрид", h)]
        ok = acc > 0 and v <= tg and not res  # засчитывается при принятой ступени и достигнутой цели на full
        sts = [fin.dm_text(dm, m, h) + (cur.against(dm, ones[(m, h)]),) for m in src.MODELS[:3]]
        note = res or f"канал {b['id']}, ступень {b['stage']} (114); шкала О (48)"
        status = STATUS[1] if ok else STATUS[0]
        lab = f"{b['id']}, {cur.kl_ru(b['kl'])}"
        out.append(Cell("Гибрид", h, tg, v, None, None, res or b["id"], None, status + (f"; {res}" if res else ""), "не применима (гибрид)",
                        "; ".join(t + a for t, _, a in sts), note, ok, sum(c for _, c, _ in sts), ones[("HAR-J", h)].release, lab, lab, pr[("Гибрид", h)]))
    return out


def counters(cells: list, root=src.ROOT) -> dict:
    """Счётчики п. 18: достигнуто и принято (из 12), завершено (из 21; status.py), основные DM и гипотезы H1.1–H1.3 (STAT/FINAL*)."""
    from . import status as S
    rows = S.rows(cells, root)
    main, hyp = fin.dm_main(root), fin.hypotheses(root)
    is_c = lambda t: t.startswith(fin.CONFIRMED)
    return {"достигнуто": (sum(c.achieved for c in cells), len(cells)), "принято": (sum(r["статус"].startswith("горизонт окончательно принят") for r in rows), len(cells)),
            "оформлено": (sum(r["статус"].startswith("горизонт завершён") for r in rows), len(rows)),  # GJR, LSTM, GRU по (69) — иной статус, в счётчик не входят (решение дирижёра)
            "основных подтверждено": (sum(is_c(r["status"]) for r in main), len(main)), "основных частично": (sum(r["status"] == fin.PARTIAL for r in main), len(main)),
            "основных подтверждено 2022–2025": (fin.oos_confirmed(main), len(main)),  # на full и на окне 2022–2025 (Ж-324 п. 8)
            "гипотез подтверждено": (sum(is_c(r["Вывод"]) for r in hyp), len(hyp)), "гипотез частично": (sum(r["Вывод"].startswith(fin.PARTIAL) for r in hyp), len(hyp))}
