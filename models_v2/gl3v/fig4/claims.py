"""Проверка четырёх утверждений диссертации по старым, воспроизведённым и новым рядам -> `FIG/FIG_UTVERZHDENIYA.md`."""
from __future__ import annotations

from ..common import evalq
from . import claims_spec as C

VERSIONS = (("первоначальная", "старые (числа скриптов диссертации)"), ("воспроизведённая", "воспроизведённые (сохранённые прогнозы)"),
            ("итоговая", "новые (итоговые ряды снимка TAB3)"))


def series_sets(rows_by_fig: dict) -> dict:
    """{версия: {(модель, h): {год: значение}}} и {(модель, h): версия ряда} из строк рисунков 3.7–3.9."""
    out = {v: {} for v, _ in VERSIONS}
    ver = {}
    for rows in rows_by_fig.values():
        for r in rows:
            h = {"3.7": 1, "3.8": 5, "3.9": 22}[r["рисунок"]]
            ver[(r["ряд"], h)] = r["версия"]
            for v, _ in VERSIONS:
                if r[v] is not None:
                    out[v].setdefault((r["ряд"], h), {})[r["x"]] = r[v]
    return {"s": out, "ver": ver}


def _pairs(s: dict, a: str, b: str, h: int) -> dict:
    """{год: (значение a, значение b)} там, где определены оба."""
    x, y = s.get((a, h), {}), s.get((b, h), {})
    return {t: (x[t], y[t]) for t in sorted(x) if t in y}


def claim1(s: dict, **_) -> tuple:
    p = _pairs(s, "Гибрид", "HAR-J", C.H_1).get(C.YEAR_1)
    if p is None:
        har = s.get(("HAR-J", C.H_1), {}).get(C.YEAR_1)
        return C.NA, f"нет ряда гибрида за {C.YEAR_1}; HAR-J {C.YEAR_1}: {har if har is None else format(har, '.4f')}"
    ok = abs(p[0] - C.HYBRID_1) <= C.TOL and abs(p[1] - C.HAR_1) <= C.TOL
    return (C.OK if ok else C.NO), f"гибрид {p[0]:.4f}, HAR-J {p[1]:.4f} (в тексте {C.HYBRID_1} и {C.HAR_1})"


def claim2(s: dict, **_) -> tuple:
    p = _pairs(s, "Гибрид", "HAR-J", C.H_2)
    if not p:
        return C.NA, "нет ряда гибрида"
    worse = [t for t, (g, b) in p.items() if not g < b]
    d = f"{len(p)} лет; не лучше HAR-J в годах: {worse or 'нет'}"
    return (C.NO if worse else C.OK), d


def _adv(p: dict, years) -> list:
    return [evalq.rel_adv(p[t][0], p[t][1]) for t in years if t in p]


def claim3(s: dict, **_) -> tuple:
    p = _pairs(s, "Гибрид", "HAR-J", C.H_3)
    crisis = [t for t in C.CRISIS if t in p]
    if not p or len(crisis) < len(C.CRISIS):
        return C.NA, "нет ряда гибрида в кризисные годы"
    rest = [t for t in p if t not in C.CRISIS]
    c, o = _adv(p, crisis), _adv(p, rest)
    ok = all(a > 0 for a in c) and sum(c) / len(c) > sum(o) / len(o)
    return (C.OK if ok else C.NO), (f"преимущество в кризисные годы {', '.join(f'{t}: {a:+.1f} %' for t, a in zip(crisis, c))}; "
                                    f"в среднем {sum(c) / len(c):+.1f} % против {sum(o) / len(o):+.1f} % в остальных {len(o)} годах")


def _major(s: dict, m: str) -> tuple:
    p = _pairs(s, m, "HAR-J", C.H_4)
    if not p:
        return None, f"{m}: нет ряда"
    k = sum(1 for g, b in p.values() if g < b)
    return 2 * k > len(p), f"{m}: точнее HAR-J в {k} из {len(p)} лет"


def claim4(s: dict, **_) -> tuple:
    parts = [_major(s, m) for m in ("LightGBM", "Гибрид")]
    txt = "; ".join(d for _, d in parts)
    if any(v is False for v, _ in parts):
        return C.NO, txt
    return (C.OK if all(v for v, _ in parts) else C.NA), txt


CLAIMS = (("1", claim1), ("2", claim2), ("3", claim3), ("4", claim4))


def is_reserve(ver: dict, h: int) -> bool:
    return "резерв" in str(ver.get(("Гибрид", h), ""))


def evaluate(rows_by_fig: dict) -> dict:
    """{номер утверждения: {версия: (статус, пояснение)}}; новый гибрид-резерв (47) — «нельзя проверить» + справочный счёт по резерву."""
    ss = series_sets(rows_by_fig)
    res: dict = {}
    for n, fn in CLAIMS:
        h = {"1": C.H_1, "2": C.H_2, "3": C.H_3, "4": C.H_4}[n]
        res[n] = {v: fn(ss["s"][v]) for v, _ in VERSIONS}
        if is_reserve(ss["ver"], h):
            st, d = res[n]["итоговая"]
            res[n]["итоговая"] = (C.NA, f"ряд «Гибрид» на h = {h} — резерв ({ss['ver'][('Гибрид', h)]}), не гибрид; справочно по резерву: {st} ({d})")
    return res


def render(res: dict, sha_note: str) -> str:
    L = ["# FIG_UTVERZHDENIYA — четыре утверждения диссертации по старым и новым рядам (Р4-FIG)", "",
         "Генерируется `python3 -W ignore -m models_v2.gl3v.fig4.build --write`; руками не править. " + sha_note, "",
         "Решение владельца (Ж-314, блок п. 12): «Не считать эти утверждения автоматически действительными для новой модели». "
         "Статусы: подтверждается / нет / нельзя проверить. Старые ряды — числа скриптов диссертации (`DISS/ISHODNYE.csv`); воспроизведённые — "
         "пересчёт сохранённых прогнозов (HAR-J — `TAB_ITOG_3.2`, остальные — `M17/M17_YEAR.csv`, печатные ряды); новые — итоговые ряды "
         "снимка TAB3 (гибрид — канал блока `hybrid` манифеста FIX R8: HH½ h1, P5½ h5, M22 h22, (114)). Критерии 3 и 4 («особенно эффективен», «большинство») в блоке не определены: "
         "объявлены в `claims_spec.py` до счёта (класс B, отменяемо). 2017 — свои ключи модели (на общих ключах год не определён).", ""]
    for n in ("1", "2", "3", "4"):
        L += [f"## {n}. {C.TEXT[n]}", f"Критерий: {C.CRITERIA[n]}.", "", "| Ряды | Статус | Числа |", "|---|---|---|"]
        L += [f"| {title} | **{res[n][v][0]}** | {res[n][v][1]} |" for v, title in VERSIONS]
        L.append("")
    L += ["## Итог", "", "| № | старые | воспроизведённые | новые |", "|---|---|---|---|"]
    L += [f"| {n} | {res[n]['первоначальная'][0]} | {res[n]['воспроизведённая'][0]} | {res[n]['итоговая'][0]} |" for n in res]
    return "\n".join(L) + "\n"

