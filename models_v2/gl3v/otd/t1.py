"""Таблица 1 (Ж-318 п. 4): семь моделей на трёх горизонтах — только из файлов программы."""

from __future__ import annotations

from .render import Doc, Section
from .src import DASH, P, OtdError, fmt, need, Src, release

MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")
HS = (1, 5, 22)
KAL_KEY = {"GJR-GARCH": "GJR", "LSTM": "LSTM", "GRU": "GRU"}  # модель -> поле `model` KAL_OSN.csv
PRINT_TAB = {"тест 2019": "3.6", "full D1": "3.7"}  # окно диссертации (SVOD/TSELI.csv) -> таблица печати
PRINT_ROW = {"Гибрид": "Гибридная"}
COLS = ["Модель", "Горизонт", "Диссертация", "Текущая М17", "Лучшая версия", "Простая версия", "Цель", "Статус"]
F_TSELI, F_STAT = P + "SVOD/TSELI.csv", P + "COVERAGE/STATUSY.csv"
F_SVOD_ST, F_CELLS, F_KAL = P + "SVOD/STATUSY.csv", P + "TAB/TAB_CELLS.csv", P + "KAL/KAL_OSN.csv"
F_ZH1 = P + "STAT/FINAL_ZH1.csv"


def _one(vs: list, what: str):
    if len(vs) > 1:
        raise OtdError(f"{what}: версий больше одной ({[v['series_id'] for v in vs]})")
    return vs[0] if vs else None


def roles(fix: dict, model: str, h: int) -> dict:
    """Роли версий модели в манифесте FIX: exact (лучшая), simple (простая), рекомендованная, непринятая простая."""
    vs = [v for v in fix["versions"] if v["model"] == model]
    w = f"FIX h={h} {model}"
    exact = _one([v for v in vs if v["role"] == "exact"], w + " exact")
    simple = _one([v for v in vs if v["role"] == "simple"], w + " simple")
    rec = _one([v for v in vs if v["recommended"]], w + " рекомендованная") or exact
    rej = _one([v for v in vs if v["role"].startswith("extra:простая не принята")], w + " непринятая простая")
    return {"exact": exact, "simple": simple, "rec": rec, "rejected": rej}


def _ver(v: dict) -> str:
    return f"{v['series_id']}: {fmt(v['m17_full_cal'])} ({v['kl']}, входов {int(v['n_inputs'])})"


def _cur(v: dict) -> str:
    cal = "КЛ0, без калибровки" if v["kl"] == "KL0" else f"{v['kl']}; без КЛ {fmt(v['m17_full_raw'])}"
    return f"{fmt(v['m17_full_cal'])} ({v['series_id']}; {cal})"


def _goal(tseli: list, m: str, h: int) -> str:
    g = need(tseli, "TSELI", модель=m, h=h)["цель Ж-312"]
    return DASH if g.strip() in ("", DASH) else fmt(g, 3)


def _diss(tseli: list, cells: list, m: str, h: int) -> str:
    win = need(tseli, "TSELI", модель=m, h=h)["окно диссертации"]
    if win not in PRINT_TAB:
        raise OtdError(f"{m} h={h}: неизвестное окно диссертации {win!r}")
    r = need(cells, "TAB_CELLS", таблица=PRINT_TAB[win], строка=PRINT_ROW.get(m, m), столбец=f"H={h}")
    ok = {"совпало": "печать воспроизведена", "не совпало": "печать не воспроизведена"}.get(r["статус_воспроизведения"], r["статус_воспроизведения"])
    return f"{r['диссертация_печать']} ({win}, табл. {PRINT_TAB[win]}; {ok})"


def build(src: Src) -> Doc:
    with src.scope() as used:
        tseli, cov, svst = src.csv(F_TSELI), src.csv(F_STAT), src.csv(F_SVOD_ST)
        cells, kal, zh1 = src.csv(F_CELLS), src.csv(F_KAL), src.csv(F_ZH1)
        fix = {h: src.json(P + f"FIX/FIX_h{h}.json") for h in HS}
        rows = []
        for m in MODELS:
            for h in HS:
                goal, diss = _goal(tseli, m, h), _diss(tseli, cells, m, h)
                stat = need(cov, "COVERAGE/STATUSY", модель=m, h=h)["статус"]
                if m in KAL_KEY:
                    k = need(kal, "KAL_OSN", model=KAL_KEY[m], h=h)
                    cur = f"без КЛ {fmt(k['M17_full_KL0'])}; с {k['selected']} {fmt(k['M17_full'])}"
                    best = f"{k['series']} (единственная версия, ролей FIX нет)"
                    simple = need(svst, "SVOD/STATUSY", модель=m, h=h)["простая версия"]
                    rows.append([m, str(h), diss, cur, best, simple, goal, f"фиксация ({stat})"])
                elif m == "Гибрид":
                    rows += _hybrid(h, fix, zh1, diss, goal, stat, hyb_simple(src, fix[h], h) if release(src) >= 12 else DASH)
                else:
                    r = roles(fix[h], m, h)
                    if r["exact"] is None or r["rec"] is None:
                        raise OtdError(f"{m} h={h}: в FIX нет точной версии")
                    simple = _ver(r["simple"]) if r["simple"] else (
                        f"— (не принята: {_ver(r['rejected'])})" if r["rejected"] else DASH)
                    rows.append([m, str(h), diss, _cur(r["rec"]), _ver(r["exact"]), simple, goal, stat])
    lint(rows)
    notes = [
        "Текущая М17 — М17 full 2017–2025 рекомендованной (или принятой) версии текущего выпуска FIX (`FIX/FIX_h{1,5,22}.json`, основная спецификация с калибровкой по (30); в скобках — версия и слой калибровки).",
        "Лучшая версия — роль `exact` манифеста FIX, простая — роль `simple`, с id версии, М17 full и числом входов; нет роли — тире.",
        "Диссертация — число, напечатанное в диссертации (`TAB/TAB_CELLS.csv`, табл. 3.6 и 3.7), окно печати — по `SVOD/TSELI.csv`. Цель — Ж-315 (`SVOD/TSELI.csv`).",
        "GJR-GARCH, LSTM, GRU: цели нет, статус «фиксация»; приведены оба числа — без калибровки и с выбранной калибровкой (`KAL/KAL_OSN.csv`). Статус — `COVERAGE/STATUSY.csv`.",
        f"Гибрид — выпуск FIX R{release(src)}, (114): канал блока `hybrid` манифеста на каждом горизонте (id, ступень и форма — в подписи канала, `STAT/FINAL_ZH1.csv`), М17 full шкалы О; резерва нет. Каналы гибрида исследовательские, выбраны после просмотра (114); статус каждого — в его подписи.",
    ]
    return Doc("OTD_T1", "Таблица 1 — семь моделей на трёх горизонтах (Ж-318 п. 4)", notes, [Section("Таблица 1", COLS, rows, key=2, tag="T1")], used)


ABL_CSV, ABL_MD = P + "T4/ABL/ABL_TABLE.csv", P + "T4/ABL/ABL.md"


def hyb_simple(src: Src, fix: dict, h: int) -> str:
    """Простая версия гибрида R12 ((134)): блок `hybrid.simple` манифеста сверяется со строкой `T4/ABL/ABL_TABLE.csv` (числа) и перечнем кандидатов `ABL.md` (имя); печатаются числа таблицы абляции."""
    sm = (fix.get("hybrid") or {}).get("simple")
    if sm is None:
        raise OtdError(f"гибрид h={h}: в манифесте FIX нет блока hybrid.simple (выпуск R12)")
    r = need(src.csv(ABL_CSV), "ABL_TABLE", h=h, id=sm["stage"])
    if sm["id"] != f"T4ABLH{h}.{sm['stage']}" or r["role"] != "off" or abs(float(r["m17_full"]) - float(sm["numbers"]["m17_full"])) > 1e-9 or abs(float(r["m17_dev"]) - float(sm["numbers"]["m17_dev"])) > 1e-9:
        raise OtdError(f"гибрид h={h}: простая версия манифеста {sm['id']} не совпадает со строкой ABL_TABLE.csv")
    cand = next((ln for ln in src.lines(ABL_MD) if ln.startswith(f"- **h = {h} (") and "Кандидаты на исключение" in ln), "")
    if f" {sm['stage']}" not in cand.split("Кандидаты на исключение", 1)[-1]:
        raise OtdError(f"гибрид h={h}: {sm['stage']} не назван кандидатом на исключение в ABL.md")
    return (f"{sm['id']}: {fmt(float(r['m17_full']))} ({sm['kl']}; атомов {r['atoms_b']} → {r['atoms']}, М17 dev {fmt(float(r['m17_dev_b']))} → {fmt(float(r['m17_dev']))}; "
            f"кандидат абляции по правилу (134): {r['text']}; исследовательская, не канал выпуска)")


def _hybrid(h: int, fix: dict, zh1: list, diss: str, goal: str, stat: str, simple: str = DASH) -> list:
    """Гибрид выпуска FIX R8, (114): одна строка на горизонт — канал блока `hybrid` манифеста FIX_h<h>.json (резерва нет); подпись канала — из `FINAL_ZH1.csv`."""
    desc = need(zh1, "FINAL_ZH1", family="main", window="full", h=h, hyp="H1.4")["hybrid"]
    hy = fix[h].get("hybrid")
    if hy is None:
        raise OtdError(f"гибрид h={h}: в FIX_h{h}.json нет блока hybrid (выпуск R8)")
    if not desc.startswith(hy["id"] + ":"):
        raise OtdError(f"гибрид h={h}: подпись канала в FINAL_ZH1 «{desc[:40]}» не начинается с id канала FIX {hy['id']}")
    return [["Гибрид", str(h), diss, f"{fmt(float(hy['numbers']['m17_full']))} ({hy['id']}; {hy['stage']})", desc, simple, goal, stat]]


def lint(rows: list) -> None:
    """Смысловые правила таблицы 1: у гибрида канал R8 и нет «резерва» (114); у GJR/LSTM/GRU цели нет."""
    for r in rows:
        m, h, cur, best, goal, st = r[0], r[1], r[3], r[4], r[6], r[7]
        if m.startswith("Гибрид") and ("резерв" in cur or "резерв" in best or "резерв" in m or "резерв" in st or not best.startswith("T4C")):
            raise OtdError(f"{m} h={h}: у гибрида выпуска R8 и позже канал T4C<цикл>H<h>.F из блока hybrid и нет «резерва»: {best[:40]} / {st}")
        if m in KAL_KEY and goal != DASH:
            raise OtdError(f"{m} h={h}: у модели без цели указана цель")
        if m in KAL_KEY and not st.startswith("фиксация"):
            raise OtdError(f"{m} h={h}: статус модели без цели — не «фиксация»")
