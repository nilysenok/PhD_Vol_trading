"""HARJ-K2: выходы в `docs/plany/harj/K2/`: SKAN.csv, STUPENI.csv, KOEF.csv, GODA.csv, RAZLOZHENIE.csv, REZULTAT.md. Все числа — из записанных рядов (`data/regen/gl3v/HARJ/K2/`) и JSON прогона;
`build()` — единственный путь от рядов к таблицам: `--out` пишет его результат, `--check` сравнивает файлы с пересборкой (ничего не пишет). В шапке csv — статус, версия кода, хэш входов (`proverka.md` п. 4)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_h1 import metr

from . import run as R, spec as S, walk as W

STATUS = "разработка; круг 2 (обучение без дефектных пар); dev (t⁺ ≤ 31.12.2021) — допуск, full (2017–2025 по дате прогноза) — только ворота, потом справочно; выборка 2026 не открывалась"
YN = {True: "да", False: "нет", None: "не считался"}
COEF = ["β_d", "β_w", "β_m", "γ_J", "α"]
FIELD_RU = {"form": "форма", "kal": "калибровка", "svob": "свободный член", "k": "k", "wm": "общий наклон w + m"}


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def header(sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n"


def csv_text(df: pd.DataFrame, sha: dict) -> str:
    return header(sha) + df.to_csv(index=False)


def skan_csv(days: pd.DataFrame, counts: list) -> str:
    """SKAN.csv: вид «день» — найденные правилом дни; вид «пары» — обучающих пар якоря и исключённых; «оценка» — исключённых среди строк оценки 2017–2025 (обязано быть 0)."""
    rows = [{"вид": "день", "бумага": r.ticker, "дата": r.date.date(), "цена_пред": r.close_prev, "цена": r.close, "отношение": f6(r.ratio), "rv_дня": f6(r.rv)} for r in days.itertuples()]
    rows += [{"вид": "оценка" if c["anchor"] == "eval" else "пары", "h": c["h"], "якорь": c["anchor"], "пар": c["train_pairs"], "исключено": c["excluded"]} for c in counts]
    cols = ["вид", "бумага", "дата", "цена_пред", "цена", "отношение", "rv_дня", "h", "якорь", "пар", "исключено"]
    df = pd.DataFrame(rows, columns=cols).astype({"h": "Int64", "пар": "Int64", "исключено": "Int64"})
    return f"# правило: |ln(close_t / close_(t-1))| > ln 5 между соседними строками бумаги; панель до {S.LAST_DATE}\n" + df.to_csv(index=False)


def frame(st: S.St, window: str) -> pd.DataFrame:
    d = pd.read_parquet(S.series_path(st.h, st.n, window))
    return d.assign(date=pd.to_datetime(d["date"]))


def load() -> dict:
    return {"dev": R._load(R.DEV), "walk": R._load(R.WALK), "control": R._load(R.CONTROL), "before": R._load(R.BEFORE)}


def role(st: S.St, chosen: str | None) -> str:
    order = [s.id for s in S.STEPS[st.h]]
    if chosen is None or order.index(st.id) < order.index(chosen):
        return "ворота: не прошла"
    return "ворота: прошла (ВЫБОР)" if st.id == chosen else "справочно, после записи выбора"


def numbers(L: dict, st: S.St) -> dict:
    """Числа ступени: М17 dev / full круга 2 (из рядов) и круга 1 (из рядов круга 1), замены фильтром, исключённые пары."""
    dv, fu = frame(st, "dev"), frame(st, "full")
    ex = sorted({v["n_excl"] for v in L["walk"]["full"][st.id]["anchors"].values()})
    rep = lambda d: int(d["repl"].sum()) if "repl" in d.columns else 0  # noqa: E731
    return {"dev": metr.m17_of(dv, "dev"), "full": metr.m17_of(fu, "full"), "dev1": metr.m17_of(R.circle1(st, "dev"), "dev"), "full1": metr.m17_of(R.circle1(st, "full"), "full"),
            "excl": "; ".join(map(str, ex)), "rep_dev": rep(dv), "rep_full": rep(fu), "rep_share": 100.0 * rep(fu) / len(fu)}


def stupeni(L: dict) -> pd.DataFrame:
    out = []
    for st in S.ALL:
        n, ch = numbers(L, st), L["walk"]["chosen"][str(st.h)]
        out.append({"горизонт": st.h, "№": st.n, "ступень": st.name, "id": st.id, "параметров": st.param, "оценок_dev": st.estimates("dev"), "оценок_full": st.estimates("full"), "k": st.k,
                    "форма": S.FORM_RU[st.form], "калибровка": S.KAL_RU[st.kal], "свободный_член": "по бумагам" if st.svob == "fe" else "общий", "общий_наклон_w+m": YN[bool(st.wm)],
                    "допущена": YN[L["dev"]["steps"][st.id]["admission"]["admitted"]], "исключено_пар_из_обучения_якоря": n["excl"], "замен_фильтром_dev": n["rep_dev"], "замен_фильтром_full": n["rep_full"],
                    "замен_доля_full_%": f6(n["rep_share"]), "М17_dev_круг2": f6(n["dev"]), "М17_full_круг2": f6(n["full"]), "М17_dev_круг1": f6(n["dev1"]), "М17_full_круг1": f6(n["full1"]),
                    "запас_к_цели_%": f6(100.0 * (S.GOAL[st.h] - n["full"]) / S.GOAL[st.h]), "в_коридоре": YN[S.CORRIDOR[st.h][0] <= n["full"] <= S.CORRIDOR[st.h][1]],
                    "выбрана": YN[st.id == ch], "роль_full": role(st, ch), "ожидание_карточки_круга2": S.expectation(st), "попало_в_ожидание": YN[S.expectation_hit(st, n["full"])]})
    return pd.DataFrame(out)


def koef(L: dict) -> pd.DataFrame:
    """Коэффициенты ступеней 1а, 1б, 1в (общий пул) по якорям: круг 1 (контроль, код без исключения) и круг 2 рядом."""
    out = []
    for st in (s for s in S.ALL if s.n in ("1a", "1b", "1v")):
        a1, a2 = L["control"][st.id]["anchors"], L["walk"]["full"][st.id]["anchors"]
        for a in sorted(a2, key=int):
            out += [{"горизонт": st.h, "ступень": st.name, "якорь": int(a), "коэффициент": c, "круг_1": f6(a1[a]["coef"][j]), "круг_2": f6(a2[a]["coef"][j]), "Δ": f6(a2[a]["coef"][j] - a1[a]["coef"][j]),
                    "пар_обучения_круг_1": a1[a]["n_train"], "пар_обучения_круг_2": a2[a]["n_train"]} for j, c in enumerate(COEF)]
    return pd.DataFrame(out)


def goda(L: dict) -> pd.DataFrame:
    """Выбранные ступени: QLIKE по годам 2017–2025 в двух усреднениях; 2019 рядом с целью теста 2019. Итог «по годам» — среднее девяти годовых пула (D1), итог «по бумагам» — М17 full проекта."""
    out = []
    for h in S.HORIZONS:
        ch = L["walk"]["chosen"][str(h)]
        if ch is None:
            continue
        st, fr = S.BY_ID[ch], frame(S.BY_ID[ch], "full")
        t, Lq = metr.by_year_tables(fr, "full"), metr.losses({"a": fr}, "full")
        n = Lq.groupby("year").size()
        for y in S.FULL_YEARS:
            out.append({"горизонт": h, "id": st.id, "ступень": st.name, "год": y, "по_годам_табл32": f6(t["pooled_year"][y]), "по_бумагам": f6(t["M17_year"][y]), "строк": int(n[y]), "бумаг": int(t["n_tickers"][y]),
                        "цель_теста_2019": S.GOAL_2019[h] if y == 2019 else ""})
        out += [{"горизонт": h, "id": st.id, "ступень": st.name, "год": "итог: по годам — среднее девяти годовых (D1); по бумагам — М17 full проекта", "по_годам_табл32": f6(t["D1"]), "по_бумагам": f6(t["M17_window"]), "строк": t["n_rows"], "бумаг": 17},
                {"горизонт": h, "id": st.id, "ступень": st.name, "год": "справочно: среднее девяти М17 года", "по_годам_табл32": "", "по_бумагам": f6(t["M17_mean_of_years"]), "строк": t["n_rows"], "бумаг": 17}]
    return pd.DataFrame(out)


def diff_fields(a: S.St, b: S.St) -> str:
    return ", ".join(FIELD_RU[k] for k in FIELD_RU if getattr(a, k) != getattr(b, k))


def razlozhenie(L: dict) -> pd.DataFrame:
    """Разности соседних ступеней круга 2 на общих строках (dev и full; full — справочно): Δ = после − до; Δ % от «до»."""
    out = []
    for h in S.HORIZONS:
        for w in ("dev", "full"):
            steps = list(S.STEPS[h])
            cf = metr.common_keys({s.n: frame(s, w) for s in steps})
            q = {n: metr.m17_of(f, w) for n, f in cf.items()}
            for a, b in zip(steps, steps[1:]):
                d = q[b.n] - q[a.n]
                out.append({"горизонт": h, "окно": w + (" (справочно)" if w == "full" else ""), "переход": f"{a.n} → {b.n}", "изменение": diff_fields(a, b), "до": f6(q[a.n]), "после": f6(q[b.n]), "Δ": f6(d),
                            "Δ_%до": f6(100.0 * d / q[a.n]), "строк": len(cf[a.n])})
    return pd.DataFrame(out)


def chosen_text(L: dict, h: int, sel: S.St | None, num: dict, raz: pd.DataFrame) -> str:
    """Выбор, коридор, ближайшие по порядку лестницы и что мешает — из чисел."""
    if sel is None:
        return f"h{h}: ни одна ступень не прошла ворота ≤ {S.GOAL[h]}"
    full = {s.n: num[s.id]["full"] for s in S.STEPS[h]}
    order = list(S.STEPS[h])
    txt = f"h{h}: ВЫБОР {sel.name}, М17 full {full[sel.n]:.4f}; " + W.corridor_text(h, order, sel, full)
    lo, hi = S.CORRIDOR[h]
    if lo <= full[sel.n] <= hi:
        return txt
    over = sorted((full[s.n], s.name) for s in order if full[s.n] > hi)
    under = sorted(((full[s.n], s.name) for s in order if full[s.n] < lo), reverse=True)
    fmt = lambda v: "; ".join(f"{n} {q:.4f}" for q, n in v) or "нет"  # noqa: E731
    inside = [(full[s.n], s.name) for s in order if lo <= full[s.n] <= hi]
    big = raz[(raz["горизонт"] == h) & raz["окно"].str.startswith("full")]
    m = big.loc[big["Δ"].abs().idxmax()]
    txt += (f". По значению М17 full (справочно, на выбор не влияет): над коридором (> {hi}): {fmt(over)}; в коридоре: {fmt(inside)}; под коридором, от ближайшей: {fmt(under)}. "
            f"Что мешает: {'ни одна из семи ступеней не в коридоре; ' if not inside else ''}между ступенями наибольший шаг — {m['переход']} ({m['изменение']}), Δ = {m['Δ']:+.4f} ({m['Δ_%до']:+.2f} %). "
            "Довести ступень до коридора можно только ухудшением модели (снять калибровку, обрезать обучение и т. п.), а оно запрещено")
    return txt


def rezultat(L: dict, num: dict, sha: dict, tabs: dict) -> str:
    sel = {h: (S.BY_ID[L["walk"]["chosen"][str(h)]] if L["walk"]["chosen"][str(h)] else None) for h in S.HORIZONS}
    head = "; ".join(f"h{h}: " + (f"{sel[h].name}, М17 full {num[sel[h].id]['full']:.4f}, " + ("В КОРИДОРЕ" if S.CORRIDOR[h][0] <= num[sel[h].id]['full'] <= S.CORRIDOR[h][1] else "ВНЕ КОРИДОРА") if sel[h] else "выбора нет") for h in S.HORIZONS)
    st = tabs["STUPENI.csv"]
    cols = ["№", "М17_dev_круг1", "М17_dev_круг2", "М17_full_круг1", "М17_full_круг2", "запас_к_цели_%", "в_коридоре", "выбрана", "ожидание_карточки_круга2", "попало_в_ожидание"]
    md = [f"# Лестница HAR-J снизу, круг 2 — обучение без дефектных пар\n\n**Итог: {head}.**\n", f"Статус: {STATUS}. Код {sha['code'][:16]}, карточка {sha['card'][:16]}, входы {sha['inputs'][:16]}.\n"]
    sk = pd.read_csv(S.DOCS / "SKAN.csv", comment="#")
    days = sk[sk["вид"] == "день"]
    md.append("## Скан панели (правило карточки, до обучения)\n\n" + "\n".join(f"- {r.бумага} {r.дата}: цена {r.цена_пред:g} → {r.цена:g} (×{r.отношение}), RV дня {r.rv_дня}" for r in days.itertuples())
              + f"\n\nНайдено дней: {len(days)}. Исключено пар из обучения (обучающих пар → исключено) — `SKAN.csv`; среди строк оценки 2017–2025 дефектных пар: {int(sk[sk['вид'] == 'оценка']['исключено'].sum())}.\n")
    for h in S.HORIZONS:
        t = st[st["горизонт"] == h][cols]
        md.append(f"## Лестница h = {h} (цель М17 full ≤ {S.GOAL[h]}, коридор {S.CORRIDOR[h][0]}–{S.CORRIDOR[h][1]})\n\n" + t.to_markdown(index=False) + "\n\n" + chosen_text(L, h, sel[h], num, tabs["RAZLOZHENIE.csv"]) + ".\n")
    g = tabs["GODA.csv"].fillna("")
    lines = []
    for h in S.HORIZONS:
        if sel[h] is None:
            continue
        r = g[(g["горизонт"] == h) & (g["год"] == 2019)].iloc[0]
        lines.append(f"- h{h}, {sel[h].name}: параметров {sel[h].param}, оценок {sel[h].estimates('dev')} (dev) / {sel[h].estimates('full')} (full); 2019: по бумагам {r['по_бумагам']}, по годам (пул) {r['по_годам_табл32']} против цели теста 2019 {S.GOAL_2019[h]}.")
    md.append("## Выбранные ступени: QLIKE по годам и 2019\n\n" + g.to_markdown(index=False) + "\n\n" + "\n".join(lines) + "\n\nПротокол `t2019` проекта — срез строк 2019 года готового ряда, отдельного обучения нет; здесь так же: 2019 — строки 2019 года ряда full выбранной ступени, "
              "«по бумагам» — М17 года, «по годам» — пул строк года.\n")
    md.append(f"## Реестр\n\nДо регистрации: записей {L['before']['all']}, N программы {L['before']['n_program']}; после dev: записей {L['dev']['reg_after_dev']['all']}, N программы {L['dev']['reg_after_dev']['n_program']} (14 пар LS2.*).\n")
    md.append("## Контроль воспроизведения круга 1\n\n" + "\n".join(f"- {s.name}: dev max_rel_f {L['dev']['steps'][s.id]['control']['max_rel_f']:.1e}, full max_rel_f {L['control'][s.id]['compare']['max_rel_f']:.1e}, ключи с исключением = круг 1: "
                                                     f"dev {L['dev']['steps'][s.id]['keys_vs_circle1']['keys_equal']}, full {L['walk']['full'][s.id]['keys_vs_circle1']['keys_equal']}" for s in S.ALL) + "\n")
    miss = "; ".join(f"{s.name}: {num[s.id]['full']:.4f} против «{S.expectation(s)}»" for s in S.ALL if not S.expectation_hit(s, num[s.id]['full'])) or "нет"
    md.append("## Отступления и оговорки\n\n"
              "- Запись выбора сделана в `K2/H1/VYBOR.md` и `K2/H5/VYBOR.md` до full ступеней выше (время — в файлах). В `ZHURNAL.md` запись не внесена: файл вне владения этой задачи, карточка требует «и в журнал» — вносит дирижёр.\n"
              "- Движки круга 1 (`harj_h1`, `harj_h5`) не принимают обучающую выборку аргументом, правка чужих файлов запрещена: `harj_k2/core.py` повторяет их цикл якорей и вызывает их же функции регрессоров, фильтра 1а/1б, σ̂², КЛ1 и сборки кадра. "
              "Контроль: при выключенном исключении ряды всех 14 ступеней совпадают с рядами круга 1 (max_rel_f выше), при включённом ключи, rv и t⁺ те же.\n"
              "- К условиям допуска карточки круга 1 добавлено: ряд dev без исключения обязан воспроизводить круг 1 до 1e-9 (иначе — остановка на ступени, остальные считаются); расхождений нет.\n"
              f"- Ожидания карточки круга 2, не попавшие: {miss}. Диапазоны карточки — оценки по одной аналогии (h1 → h5), не расчёт; причины расхождений h5 не исследовались.\n"
              "- Full ступеней круга 1 для контроля воспроизведения считался после записи обоих выборов. Значения с датами 2026 не печатались и в метрики не входят.\n"
              "- «Ближайшие сверху и снизу по порядку лестницы» — последняя не прошедшая ворота ступень ниже выбранной и сама выбранная; если выбрана нижняя ступень (1а), ближайшей сверху по лестнице нет; значения по числам — справочно, в строке под таблицей лестницы.\n")
    return "\n".join(md)


def build() -> dict:
    L = load()
    sha = L["before"]["sha"]
    num = {st.id: numbers(L, st) for st in S.ALL}
    tabs = {"STUPENI.csv": stupeni(L), "KOEF.csv": koef(L), "GODA.csv": goda(L), "RAZLOZHENIE.csv": razlozhenie(L)}
    texts = {k: csv_text(v, sha) for k, v in tabs.items()}
    return {**texts, "REZULTAT.md": rezultat(L, num, sha, tabs)}


def cmd_out() -> list:
    out = build()
    for f, v in out.items():
        (S.DOCS / f).write_text(v, encoding="utf-8")
    return [f"записано: {', '.join(out)}"]


def check() -> list:
    """Только чтение: выбор = первая снизу допущенная прошедшая ворота; VYBOR раньше full ступеней выше выбранной; таблицы = пересборка из рядов."""
    if not all((S.OUT / f).exists() for f in (R.DEV, R.WALK, R.CONTROL, R.BEFORE)):
        return ["нет результатов прогона (DEV, WALK, CONTROL, REG_BEFORE .json)"]
    L, bad = load(), []
    for h in S.HORIZONS:
        order = S.STEPS[h]
        q = {s.id: metr.m17_of(frame(s, "full"), "full") for s in order}
        want = next((s.id for s in order if L["dev"]["steps"][s.id]["admission"]["admitted"] and q[s.id] <= S.GOAL[h]), None)
        if want != L["walk"]["chosen"][str(h)]:
            bad.append(f"h{h}: выбор {L['walk']['chosen'][str(h)]} ≠ первой снизу прошедшей ворота {want}")
        v = S.DOCS / f"H{h}" / "VYBOR.md"
        if not v.exists():
            bad.append(f"h{h}: нет VYBOR.md")
        elif want:
            above = [s for s in order[[s.id for s in order].index(want) + 1:] if S.series_path(h, s.n, "full").exists()]
            bad += [f"{s.id}: full записан раньше VYBOR.md" for s in above if S.series_path(h, s.n, "full").stat().st_mtime < v.stat().st_mtime]
    for f, v in build().items():
        if not (S.DOCS / f).exists() or (S.DOCS / f).read_text(encoding="utf-8") != v:
            bad.append(f"{f}: расходится с пересборкой из рядов")
    return bad
