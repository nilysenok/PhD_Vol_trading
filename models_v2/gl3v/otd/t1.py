"""Таблица 1 (Ж-318 п. 4): семь моделей на трёх горизонтах — только из файлов программы."""

from __future__ import annotations

from .render import Doc, Section
from .src import DASH, P, OtdError, fmt, need, Src

MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")
HS = (1, 5, 22)
KAL_KEY = {"GJR-GARCH": "GJR", "LSTM": "LSTM", "GRU": "GRU"}  # модель -> поле `model` KAL_OSN.csv
PRINT_TAB = {"тест 2019": "3.6", "full D1": "3.7"}  # окно диссертации (SVOD/TSELI.csv) -> таблица печати
PRINT_ROW = {"Гибрид": "Гибридная"}
COLS = ["Модель", "Горизонт", "Диссертация", "Текущая М17", "Лучшая версия", "Простая версия", "Цель", "Статус"]
RESERVE = "резерв, не достижение гибрида"
F_TSELI, F_STAT = P + "SVOD/TSELI.csv", P + "COVERAGE/STATUSY.csv"
F_SVOD_ST, F_CELLS, F_KAL = P + "SVOD/STATUSY.csv", P + "TAB/TAB_CELLS.csv", P + "KAL/KAL_OSN.csv"
F_ZH1, F_C7S = P + "STAT/FINAL_ZH1.csv", P + "T4/C7/C7_FULL_STATS.csv"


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
        cells, kal, zh1, c7s = src.csv(F_CELLS), src.csv(F_KAL), src.csv(F_ZH1), src.csv(F_C7S)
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
                    rows += _hybrid(h, fix, c7s, zh1, diss, goal, stat, tseli)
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
        "Гибрид: h = 1 — D1 над B0 = L; h = 5 — C7 ANC, резерв HAR-C отдельной справочной строкой (не достижение гибрида); h = 22 — гибрида нет, резерв LightGBM.",
    ]
    return Doc("OTD_T1", "Таблица 1 — семь моделей на трёх горизонтах (Ж-318 п. 4)", notes, [Section("Таблица 1", COLS, rows, key=2, tag="T1")], used)


def _hybrid(h: int, fix: dict, c7s: list, zh1: list, diss: str, goal: str, stat: str, tseli: list) -> list:
    desc = need(zh1, "FINAL_ZH1", family="main", window="full", h=h, hyp="H1.4")["hybrid"]
    f = float(need(c7s, "C7_FULL_STATS", h=h, base="H")["m17_F"])
    if h == 22:
        lg = roles(fix[22], "LightGBM", 22)["rec"]
        return [["Гибрид", "22", diss, f"{fmt(f)} (резерв = LightGBM {lg['series_id']}, КЛ0)",
                 f"гибрида нет, резерв LightGBM ({lg['series_id']}); {desc}", DASH, goal,
                 f"резерв: гибрида нет, резерв LightGBM (не достижение гибрида); {stat}"]]
    hy = fix[h].get("hybrid")
    if h == 5:
        if hy is None or abs(float(hy["numbers"]["m17_full"]) - f) > 1e-9:
            raise OtdError("гибрид h=5: M17 full FIX не равна C7_FULL_STATS.csv")
        hc = roles(fix[5], "HAR-C", 5)["rec"]
        return [["Гибрид", "5", diss, f"{fmt(f)} ({hy['id']}; {hy['kl']})", f"{hy['id']}: {desc}", DASH, goal, stat],
                ["Гибрид: резерв HAR-C (справочно)", "5", DASH, _cur(hc), _ver(hc), DASH, goal, RESERVE]]
    return [["Гибрид", "1", diss, f"{fmt(f)} (шкала О)", desc, DASH, goal, stat]]


def lint(rows: list) -> None:
    """Смысловые правила таблицы 1: резерв не засчитывается гибриду; у GJR/LSTM/GRU цели нет."""
    for r in rows:
        m, h, cur, best, goal, st = r[0], r[1], r[3], r[4], r[6], r[7]
        if m.startswith("Гибрид") and ("резерв" in cur or "резерв" in best or "резерв" in m):
            if not st.startswith("резерв") or "не достижение гибрида" not in st and "резерв HAR-C" not in m:
                raise OtdError(f"{m} h={h}: резерв подписан не как «не достижение гибрида»: {st}")
            if "цель достигнута" in st and "не достигнута" not in st or "достижение гибрида" in st.replace("не достижение гибрида", ""):
                raise OtdError(f"{m} h={h}: резерв подписан достижением гибрида")
        if m in KAL_KEY and goal != DASH:
            raise OtdError(f"{m} h={h}: у модели без цели указана цель")
        if m in KAL_KEY and not st.startswith("фиксация"):
            raise OtdError(f"{m} h={h}: статус модели без цели — не «фиксация»")
