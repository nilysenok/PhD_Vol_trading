"""LEST HJ5, Ж-349: таблицы и тексты циклов до коридора — чистые функции от строк циклов `kor.make_rows` (обучения нет, ряды не читаются).
SHAG.csv / SHAG.md — один цикл (одна ступень); CIKLY_HJ5.csv — все 11 строк по порядку плана; ITOG.md — первая строка: ступень в коридоре либо «пол достигнут вне коридора»."""
from __future__ import annotations

import json

import pandas as pd

from . import crit, spec as S

STATUS = "разработка; циклы до коридора (Ж-349); отбор только по dev, full (по дате прогноза) — только проверка «в коридоре или нет»; выборка 2026 не открывалась"
NA = "не считался"


def header(sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n"


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def yn(b) -> str:
    return "да" if b else "нет"


def pct(m):
    return None if m is None else f6(crit.reserve_pct(m))


def cor_text(lo: float, hi: float) -> str:
    return f"{lo:.3f}–{hi:.3f}".replace(".", ",")


def status_text(r: dict) -> str:
    if r.get("stopped_by"):
        return f"не считался: остановка на {r['stopped_by']}"
    return {"old": "посчитано 03.12 до правила коридора, без пересчёта", "kor": "считался в цикле коридора (регистрация full до счёта)"}[r["source"]]


def shag_row(r: dict, lo: float, hi: float) -> dict:
    """Одна строка цикла: ступень, состав, сложность, М17 dev и full, запас, коридор, ожидание плана, время регистрации и ряда."""
    return {"цикл": f"H5-{r['n']}", "ступень": r["name"], "id": r["id"], "HAR": yn(r["har"]), "нет_компонент": ",".join(r["missing"]) or "—", "параметров": r["params"],
            "оценок_dev": r["est_dev"], "оценок_full": r["est_full"], "переоценка_раз_в_лет": r["k"], "переоценок_full": r["reest_full"], "переоценка_не_реже_2_лет": yn(r["reest_ok"]), "КЛ": r["kl"],
            "М17_dev": f6(r["m17_dev"]), "М17_full": f6(r["m17_full"]), "цель": S.TARGET, "запас_к_цели_%": pct(r["m17_full"]), "коридор": cor_text(lo, hi),
            "в_коридоре": yn(r["in_corr"]), "положение": r["pos"], "ожидание_плана": r["exp_text"], "попало_в_ожидание": yn(r["hit"]), "решение": r["decision"],
            "реестр_id": r["reg_id"], "время_регистрации": r["reg_time"], "время_ряда": r["ser_time"], "источник_full": status_text(r)}


def shag_row_frame(r: dict, lo: float, hi: float) -> pd.DataFrame:
    return pd.DataFrame([shag_row(r, lo, hi)])


def shag_md(r: dict, lo: float, hi: float) -> str:
    har = "HAR (d, w, m, J)" if r["har"] else f"не HAR: нет {','.join(r['missing'])}"
    L = [f"Цикл H5-{r['n']}: {r['name']} ({r['id']}), {har}; {r['params']} параметров, {r['est_dev']} оценок dev, переоценка раз в {r['k']} г. (не реже раза в два года: {yn(r['reest_ok'])}), {r['kl']}.",
         f"М17 dev {r['m17_dev']:.4f}; М17 full {r['m17_full']:.4f}; цель {S.TARGET}, запас {crit.reserve_pct(r['m17_full']):.2f} %; коридор {cor_text(lo, hi)}: {r['pos']}.",
         f"Ожидание плана: {r['exp_text']} — {'попало' if r['hit'] else 'не попало'}.",
         f"Источник full: {status_text(r)}; реестр {r['reg_id']} от {r['reg_time']}; ряд записан {r['ser_time']}.",
         f"Решение: {r['decision']}."]
    return "\n".join(L) + "\n"


def cikly_frame(rows: list, lo: float, hi: float) -> pd.DataFrame:
    out = []
    for r in rows:
        done = r["m17_full"] is not None
        out.append({"цикл": f"H5-{r['n']}", "ступень": r["name"], "id": r["id"], "HAR": yn(r["har"]), "нет_компонент": ",".join(r["missing"]) or "—", "параметров": r["params"],
                    "оценок_dev": r["est_dev"], "переоценка_раз_в_лет": r["k"], "КЛ": r["kl"], "М17_dev": f6(r["m17_dev"]),
                    "М17_full": f6(r["m17_full"]) if done else status_text(r), "цель": S.TARGET, "запас_к_цели_%": pct(r["m17_full"]) if done else "", "коридор": cor_text(lo, hi),
                    "в_коридоре": yn(r["in_corr"]) if done else "", "положение": r["pos"] if done else "", "ожидание_плана": r["exp_text"],
                    "попало_в_ожидание": yn(r["hit"]) if done else "", "статус": status_text(r), "решение": r["decision"] if done else ""})
    return pd.DataFrame(out)


def neighbours(rows: list, s1: float, lo: float, hi: float) -> tuple:
    """Ближайшая снизу и сверху к коридору по М17 full среди посчитанных ступеней цикла и стартовой S1: ((М17, имя) | None, (М17, имя) | None)."""
    pts = [(r["m17_full"], r["name"]) for r in rows if r["m17_full"] is not None] + [(s1, "S1 (старт)")]
    return max((p for p in pts if p[0] < lo), default=None), min((p for p in pts if p[0] > hi), default=None)


def first_line(rows: list, lo: float, hi: float) -> str:
    w = next((r for r in rows if r["m17_full"] is not None and r["stop"]), None)
    if w:
        tail = "HAR-J" if w["har"] else f"НЕ HAR (нет {','.join(w['missing'])}) — решение владельца"
        return f"Ступень в коридоре {cor_text(lo, hi)}: {w['name']} ({w['id']}), М17 full {w['m17_full']:.4f}, запас {crit.reserve_pct(w['m17_full']):.2f} %, {w['params']} параметров, {w['est_dev']} оценок dev; {tail}"
    last = rows[-1]
    return f"Пол достигнут вне коридора: запас задан целью, упрощать некуда (пол {last['name']}, М17 full {last['m17_full']:.4f}, коридор {cor_text(lo, hi)})"


def itog_text(rows: list, s1: float, lo: float, hi: float, sha: dict, ctrl: dict, rg: dict, notes: list) -> str:
    below, above = neighbours(rows, s1, lo, hi)
    fmt = lambda p: "нет" if p is None else f"{p[1]} — М17 full {p[0]:.4f}"  # noqa: E731
    L = [first_line(rows, lo, hi), "", f"Статус: {STATUS}.", "", "## Ближайшие ступени к коридору (по М17 full среди посчитанных)", "",
         f"- снизу: {fmt(below)}", f"- сверху: {fmt(above)}", "- М17 full вдоль лестницы не монотонен: ступени без калибровки и с общим свободным членом лежат выше цели, калиброванные — ниже коридора", "",
         "## Циклы", ""]
    for r in rows:
        v = f"М17 dev {r['m17_dev']:.4f}, М17 full {r['m17_full']:.4f} ({r['pos']}), запас {crit.reserve_pct(r['m17_full']):.2f} %; ожидание плана {'попало' if r['hit'] else 'не попало'}" if r["m17_full"] is not None else status_text(r)
        L.append(f"- H5-{r['n']} {r['name']} ({'HAR' if r['har'] else 'не HAR'}; {r['params']} пар., {r['est_dev']} оц. dev, k = {r['k']}): {v}")
    L += ["", "## Контроли", ""] + [f"- {k}: {v}" for k, v in ctrl.items()]
    L += ["", "## Отступления и пометки", ""] + [f"- {x}" for x in notes]
    L += ["", "## sha и реестр", "", f"- код {sha['code']}", f"- карточка {sha['card']}", f"- входы {sha['inputs']}",
          f"- реестр: пар (id, h) до {rg['before']}, после {rg['after']}; N программы {rg['n_before']} → {rg['n_after']}", ""]
    return "\n".join(L)


def manifest(sha: dict, ctrl: dict, rg: dict, rows: list, lo: float, hi: float) -> str:
    stop = next((r["name"] for r in rows if r["m17_full"] is not None and r["stop"]), None)
    return json.dumps({"status": STATUS, "sha": sha, "controls": ctrl, "registry": rg, "stopped_at": stop, "corridor": [lo, hi], "target": S.TARGET,
                       "steps": {r["name"]: r["m17_full"] for r in rows}}, indent=1, sort_keys=True, ensure_ascii=False)
