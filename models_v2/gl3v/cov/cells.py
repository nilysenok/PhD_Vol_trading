"""Главная таблица 12 ячеек (Ж-314 п. 18): цель, лучшая / простая / рекомендованная QLIKE, S по (42), статусы п. 4.1, статистика, гибрид по (47)."""

from __future__ import annotations

from dataclasses import dataclass

from . import src

S_LIMIT = 10.0  # (42): S > 10 % — обязательна проверка простоты
RESERVE = {5: "HAR-C + КЛ1", 22: "HAR-J FINAL (КЛ0)"}  # база гибрида (T4/C2, hyb.BASE) — резерв при непринятых ступенях
SHEETS = {"HAR-J": "лист Р4-T1S", "XGBoost": "лист Р4-T23S", "LightGBM": "лист Р4-T23S"}  # S > 10 %: проверка продолжается по (50)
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


def s_pct(target: float, rec: float) -> float:
    return 100 * (target - rec) / target


def _find(vers: list, sid: str, kl: str, where: str) -> float:
    for v in vers:
        if v.get("series_id") == sid and v["kl"] == kl:
            return v["m17_full_cal"]
    raise SystemExit(f"ОТКАЗ: {where}: версия {sid}/{kl} из NI_FIX.csv не найдена в манифесте FIX")


def _versions(model: str, h: int, vers: list, ni: dict) -> tuple:
    """(лучшая, простая, рекомендованная, id рекомендованной, текст проверки простоты) по манифесту и NI_FIX.csv (толкование (49))."""
    mine = [v for v in vers if v["model"] == model and v.get("series_id") != src.HARC_ID]
    where = f"{model} h={h}"
    best = min(v["m17_full_cal"] for v in mine)
    r = ni.get((h, model))
    if r is not None and r["simple_id"]:
        simple = _find(mine, r["simple_id"], r["simple_kl"], where)
        exact = _find(mine, r["exact_id"], r["exact_kl"], where)
        acc = r["accepted"] == "да"
        return best, simple, (simple if acc else exact), (r["simple_id"] if acc else r["exact_id"]), r["verdict"]
    rec = [v for v in mine if v.get("recommended")]
    if len(rec) != 1:
        raise SystemExit(f"ОТКАЗ: {where}: рекомендованных версий в манифесте {len(rec)}, нужна одна")
    sm = [v["m17_full_cal"] for v in mine if v["role"] == "simple"]
    return best, (sm[0] if sm else None), rec[0]["m17_full_cal"], rec[0]["series_id"], (r["verdict"] if r else "пары нет")


def _stat(dm: list, model: str, h: int) -> tuple:
    """Гибрид против модели: основное семейство, full (статус, число подтверждённых)."""
    rs = [r for r in dm if r["family"] == "main" and r["window"] == "full" and int(r["h"]) == h and r["base"].startswith(model + ":")]
    if len(rs) != 1:
        raise SystemExit(f"ОТКАЗ: DM_TEKUSHCHIE.csv: для {model} h={h} строк main/full {len(rs)}, нужна одна")
    r = rs[0]
    p = lambda x: f"{float(x):.3f}".replace(".", ",")
    t = f"гибрид против {model}: {r['status']}" + (" (на момент прогона DM)" if r["status"] == "нет ряда" else f" (p Холма {p(r['p_holm'])}; p бутстрапа {p(r['p_boot'])})")
    return t, int(r["status"] == "подтверждена")


def _hybrid(root, h: int) -> tuple:
    """(m17 гибрида на шкале цели, принятых ступеней, резерв-текст или '')."""
    if h == 1:
        from ..svod.hyb import parse_md
        co = parse_md(src.text(root, f"{src.OT}/T4/C2/C2H1_FULL.md"))
        if co is None:
            raise SystemExit("ОТКАЗ: C2H1_FULL.md: нет строки F или столбцов m17_C, m17_O")
        v = co[1]
        acc = sum(r["accepted"] == "True" for r in src.rows(root, f"{src.OT}/T4/C2/C2H1_R1.csv"))
        return v, acc, ""
    full = {r["series"]: r for r in src.rows(root, f"{src.OT}/T4/C2/{'C2_FULL' if h == 5 else 'C2H22_FULL'}.csv")}
    acc = sum(r["accepted"] == "True" for r in src.rows(root, f"{src.OT}/T4/C2/{'C2_R1' if h == 5 else 'C2H22_R1'}.csv"))
    res = f"резерв = {RESERVE[h]}" if acc == 0 and abs(float(full["F"]["m17_full"]) - float(full["H"]["m17_full"])) <= 1e-9 else ""
    return float(full["F"]["m17_full"]), acc, res


def build(root=src.ROOT) -> list:
    mf, ni = src.manifests(root), src.ni_fix(root)
    goals = {(r["модель"], int(r["h"])): float(r["цель Ж-312"]) for r in src.rows(root, f"{src.OT}/SVOD/TSELI.csv") if r["цель Ж-312"] != "—"}
    st = {(r["модель"], int(r["h"])): r["статус"] for r in src.rows(root, f"{src.OT}/SVOD/STATUSY.csv")}
    dm = src.rows(root, f"{src.OT}/STAT/DM_TEKUSHCHIE.csv")
    out = []
    for h in src.HS:
        for m in src.MODELS[:3]:
            b, sm, rec, rid, verdict = _versions(m, h, mf[h], ni)
            tg, s = goals[(m, h)], s_pct(goals[(m, h)], rec)
            fin = st[(m, h)] in src.FINISHED
            status = STATUS[3] if fin else STATUS[0] if rec > tg else STATUS[2] if s > S_LIMIT else STATUS[1]
            simp = verdict if verdict != "пары нет" and not verdict.startswith("пары нет") else ("обязательна, пары нет" if s > S_LIMIT else "не требуется (S ≤ 10 %)")
            if s > S_LIMIT:
                simp += f"; продолжается по (50): {SHEETS[m]}"
            t, c = _stat(dm, m, h)
            out.append(Cell(m, h, tg, b, sm, rec, rid, s, status, simp, t, "", rec <= tg, c))
    for h in src.HS:
        v, acc, res = _hybrid(root, h)
        tg = goals[("Гибрид", h)]
        ok = acc > 0 and v <= tg and not res  # (47): засчитывается только при принятой ступени и достигнутой цели на full
        sts = [_stat(dm, m, h) for m in src.MODELS[:3]]
        note = res or f"принято ступеней: {acc}; шкала О (48)"
        status = STATUS[3] if st[("Гибрид", h)] in src.FINISHED else STATUS[1] if ok else STATUS[0]
        out.append(Cell("Гибрид", h, tg, v, None, None, res or "F", None, status + (f"; {res}" if res else ""), "не применима (гибрид)",
                        "; ".join(t for t, _ in sts), note, ok, sum(c for _, c in sts)))
    return out


def counters(cells: list, root=src.ROOT) -> dict:
    st = {(r["модель"], int(r["h"])): r["статус"] for r in src.rows(root, f"{src.OT}/SVOD/STATUSY.csv")}
    dm = src.rows(root, f"{src.OT}/STAT/DM_TEKUSHCHIE.csv")
    main = [r for r in dm if r["family"] == "main" and r["window"] == "full"]
    h1x = [r for r in dm if r["family"] == "h1x" and r["window"] == "full"]
    fin12 = sum(c.status == STATUS[3] for c in cells)
    all21 = sum(1 for (m, _), s in st.items() if s in src.FINISHED and "HAR-C" not in m)
    return {"достигнуто": (sum(c.achieved for c in cells), len(cells)), "принято": (fin12, len(cells)),
            "оформлено": (all21, 21), "основных подтверждено": (sum(r["status"] == "подтверждена" for r in main), len(main)),
            "гипотез подтверждено": (sum(r["status"] == "подтверждена" for r in h1x), len(h1x))}
