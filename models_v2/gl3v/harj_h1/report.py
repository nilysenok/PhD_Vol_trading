"""HARJ-H1: запись выходов `docs/plany/harj/H1/` (`--out`) и проверка только чтением (`--out-check`). Числа REZULTAT.md берутся из таблиц, не вписываются руками."""
from __future__ import annotations

import json

import pandas as pd

from . import out, reg, spec as S, walk as W
from .run import DEV, VYBOR, WALK_JSON, BEFORE

FILES = ("STUPENI.csv", "RAZLOZHENIE.csv", "GODA.csv", "REPL.csv")
T2019 = S.ROOT / "docs/otchety/gl3v/TAB/T2019/T2019.csv"
TARGET_2019 = 0.297


def build() -> dict:
    """Все таблицы из рядов и состояний DEV.json / WALK.json (ряды full всех ступеней обязаны быть посчитаны)."""
    dev, walk = json.loads(DEV.read_text()), json.loads(WALK_JSON.read_text())
    if len(walk["full"]) != len(S.STEPS):
        raise SystemExit("full не у всех ступеней: сначала --rest")
    from . import metr  # noqa: PLC0415

    q = {w: {s.n: metr.m17_of(out.frame_of(s.n, w), w) for s in S.STEPS} for w in ("dev", "full")}
    chosen = walk["chosen"] or "1v"
    return {"STUPENI.csv": out.stupeni(dev, walk, q), "RAZLOZHENIE.csv": pd.concat([out.razlozhenie("full"), out.razlozhenie("dev")], ignore_index=True),
            "GODA.csv": out.goda(chosen), "REPL.csv": out.repl_table(), "_q": q, "_dev": dev, "_walk": walk, "_chosen": walk["chosen"]}


def _md(df: pd.DataFrame, cols: dict, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
    for r in df.to_dict("records"):
        lines.append("| " + " | ".join(fmt.get(c, lambda v: str(v))(r[c]) if isinstance(r[c], (int, float, bool)) or c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def corridor_extra(full: dict, chosen: str | None) -> str:
    """Среди ВСЕХ ступеней (включая выбранную): ближайшие к коридору снизу и сверху и что мешает (числа — из М17 full таблицы ступеней; на выбор не влияют)."""
    lo, hi = S.CORRIDOR
    inside = [n for n, v in full.items() if lo <= v <= hi]
    if inside:
        return "В коридор попали ступени: " + ", ".join(S.BY_N[n].name for n in inside) + "."
    up = min(((v, n) for n, v in full.items() if v > hi), default=None)
    dn = max(((v, n) for n, v in full.items() if v < lo), default=None)
    part = lambda x, side: "нет" if x is None else f"{S.BY_N[x[1]].name} ({x[0]:.6f}; {side} границы на {abs(x[0] - (hi if x[0] > hi else lo)):.4f}, {100 * abs(x[0] - (hi if x[0] > hi else lo)) / (hi if x[0] > hi else lo):.1f} %)"  # noqa: E731
    return (f"Ни одна из восьми ступеней в коридор не попала. Ближайшая к нему снизу — {part(dn, 'ниже нижней')}; ближайшая сверху — {part(up, 'выше верхней')}. "
            "Между ними ступеней в лестнице карточки нет; значение внутри коридора получилось бы только у ступени «хуже» выбранной и «лучше» 1а по форме — такой ступени в карточке нет, а специально ухудшать модель нельзя (разд. 3, «специальное ухудшение»).")


def diag_levels(w: dict) -> str:
    """Диагностика форм 1а/1б по записанным сведениям якоря 2025 (full): границы цели обучения, наклоны, соотношение медианы прогноза и факта. Числа — из WALK.json и рядов."""
    from . import metr  # noqa: PLC0415

    lines = []
    for n in ("1a", "1b"):
        a = w["full"][n]["info"]["2025"]
        fr = metr.clip(pd.read_parquet(S.series_path(n, "full")), "full")
        pos = fr[fr["rv"] > 0]
        lines.append(f"- {S.BY_N[n].name}: якорь 2025 (обучение — пары до 31.12.2023, {a['n_train']} пар): цель обучения min {a['lo']:.3e}, max {a['hi']:.4g}, среднее {a['mean']:.3e}; "
                     f"наклоны (d, w, m, J) {', '.join(f'{c:.3g}' for c in a['coef'][:4])}, свободный член {a['coef'][4]:.3g}; медиана факта по ряду {pos['rv'].median():.3e}, медиана прогноза {pos['f'].median():.3e}, "
                     f"медиана отношения факт / прогноз {float((pos['rv'] / pos['f']).median()):.3f}")
    return "\n".join(lines)


def rezultat(t: dict) -> str:
    st, rz, gd = t["STUPENI.csv"], t["RAZLOZHENIE.csv"], t["GODA.csv"]
    full = dict(zip(st["n"], st["m17_full"]))
    ch = S.BY_N[t["_chosen"]] if t["_chosen"] else None
    qc = full[ch.n] if ch else None
    head = (f"**Выбрана ступень {ch.name} ({ch.id}): М17 full = {qc:.6f}; цель {S.GOAL}; " + ("в коридоре" if S.CORRIDOR[0] <= qc <= S.CORRIDOR[1] else "ВНЕ коридора") + f" {S.CORRIDOR[0]}–{S.CORRIDOR[1]}.**"
            if ch else "**Ни одна допущенная ступень не прошла цель.**")
    f6 = lambda v: f"{v:.6f}"  # noqa: E731
    p2 = lambda v: f"{v:.2f}"  # noqa: E731
    tab = _md(st, {"name": "Ступень", "id": "id", "params": "пар.", "estimates_dev": "оц. dev", "estimates_full": "оц. full", "k": "k", "calibration": "калибровка", "admitted": "допущена",
                   "m17_dev": "М17 dev", "m17_full": "М17 full", "reserve_pct": "запас %", "in_corridor": "в коридоре", "chosen": "выбрана", "full_role": "full — роль", "expectation": "ожидание карточки", "hit_expectation": "попало"},
              {"m17_dev": f6, "m17_full": f6, "reserve_pct": p2})
    path = _md(rz[rz["window"].str.startswith("full")], {"transition": "Переход", "one_change": "Одно изменение?", "before": "до", "after": "после", "delta": "Δ", "delta_pct": "Δ %", "share_of_path_pct": "доля пути %", "rows": "строк"},
               {"before": f6, "after": f6, "delta": lambda v: f"{v:+.6f}", "delta_pct": lambda v: f"{v:+.2f}", "share_of_path_pct": lambda v: "—" if v != v else f"{v:.1f}"})
    yrs = []
    for v in dict.fromkeys(gd["version"]):
        g = gd[gd["version"] == v]
        by = g[g["averaging"].str.startswith("по бумагам (")].set_index("year")["value"]
        pool = g[g["averaging"].str.startswith("по годам (")].set_index("year")["value"]
        yrs.append(f"### {v}\n\n| год | " + " | ".join(str(y) for y in S.FULL_YEARS) + " |\n|---|" + "---|" * 9 + "\n| по бумагам (М17 года) | " + " | ".join(f"{by[y]:.4f}" for y in S.FULL_YEARS)
                   + " |\n| по годам (таблица 3.2) | " + " | ".join(f"{pool[y]:.4f}" for y in S.FULL_YEARS) + " |\n\n" + "; ".join(f"{r.averaging}: {r.value:.6f}" for r in g[g["year"] == 0].itertuples())
                   + f". 2019 год скользящей валидации: по бумагам {by[2019]:.4f}, по годам {pool[2019]:.4f} (цель теста 2019 — {TARGET_2019}).")
    t19 = pd.read_csv(T2019)
    t19r = t19[(t19["id"] == "T2019.HARJ.exact") & (t19["h"] == 1)]
    t19s = f"Число протокола `t2019` проекта есть только у точной версии (id `T2019.HARJ.exact`, h1, обучение t⁺ ≤ 31.12.2018): М17 {float(t19r['qlike_m17'].iloc[0]):.4f}. Для остальных ступеней t2019 не считался." if len(t19r) else ""
    w, dv = t["_walk"], t["_dev"]
    ctrl = [f"- {S.BY_N[n].name} dev: ряд воспроизводит сохранённый: ключи равны {c['keys_equal']}, макс. отн. расхождение f {c['max_rel_f']:.1e} (допуск {S.TOL_REPRO:g}), rv и t⁺ равны: {c['rv_equal'] and c['tp_equal']}"
            for n, c in ((n, dv['steps'][n]['control']) for n in ("1v", "2"))]
    for n in ("1v", "2"):
        c = w["full"][n]["info"].get("control")
        if c:
            ctrl.append(f"- {S.BY_N[n].name} full: ключей {c['n_common']} (наш {c['n_mine']}, готовый {c['n_saved']}), макс. отн. расхождение f {c['max_rel_f']:.1e}, rv и t⁺ равны: {c['rv_equal'] and c['tp_equal']}")
    b, a = json.loads(BEFORE.read_text()), dv["reg_after_dev"]  # снимок на момент записи наших строк: живой реестр растёт от чужих записей (класс № 178)
    note = W.corridor_note(ch, qc, full) if ch else "ступеней, проходящих цель, нет"
    repl = t["REPL.csv"].groupby(["step", "window"])[["n_replaced", "n_forecasts"]].sum()
    repl_s = "; ".join(f"{i[0]} {i[1]}: заменено {int(r.n_replaced)} из {int(r.n_forecasts)}" for i, r in repl.iterrows())
    return "\n\n".join([f"# Лестница HAR-J снизу, h = 1 — результат\n\n{head}", f"Соседи выбранной по М17 full (без неё самой): {note}.\n\n{corridor_extra(full, t['_chosen'])}", "## Лестница целиком (М17 full — окно 2017–2025 по дате прогноза; роль full — «ворота» или «справочно»)", tab,
                        "## Разложение пути exact → R9 (full, справочно; общие строки; Δ % от «до», доля — от Δ всего пути)", path + f"\n\nСумма шагов цепи минус Δ пути: {rz['chain_sum_minus_path'].iloc[0]:.2e}. Версия на dev — `RAZLOZHENIE.csv`.",
                        "## QLIKE по годам 2017–2025 (full): выбранная и точная версия", *yrs, t19s, "## Контроли воспроизведения", "\n".join(ctrl),
                        f"## Фильтр 1а/1б (замены прогноза средним обучения якоря)\n\n{repl_s}. Таблица по году и бумаге — `REPL.csv`. Фильтр объявлен до счёта и не менялся; границы — min и max цели обучения якоря, поэтому выброс в самой цели обучения расширяет «допустимый» диапазон (см. диагностику ниже).\n\n### Диагностика форм (только чтение, на правила не влияет)\n\n{diag_levels(w)}",
                        f"## Реестр\n\nДо регистрации: записей {b['all']}, N программы {b['n_program']}. После: записей {a['all']}, N программы {a['n_program']}; наши пары — регистраций {a['reg']}, результатов {a['res']}.",
                        "## Отступления\n\n" + "\n".join(f"- {d}" for d in DEVIATIONS)])


DEVIATIONS = ["Окно full — по дате прогноза 2017…2025 (определение проекта, Ж-348 п. 1): цели последних дней декабря 2025 лежат в январе 2026 и читаются из панели; значения 2026 года не печатались и в метрику не входят.",
              "Регистрация — одна пара (id, h = 1) на ступень со scope dev: реестр различает пары по (id, h), ворота full — того же id. Регистрировались только ступени «считать» (1а, 1б, 3, 4, 5); 1в, 2, 6 — существующие id, их воспроизведение — контроль.",
              "До регистрации один раз запускалась отладочная сверка только контрольных ступеней 1в и 2 на dev (их числа уже записаны в проекте); ни одна из пяти регистрируемых ступеней до регистрации не считалась.",
              "Прогрев 2016 в ряд не входит (кадр проекта отбрасывает его же); якоря 2017, 2017 + k, …, 2025.",
              "Скачок в 1а — уровень `jump` панели (min 0, отрицательных нет), в 1б — √J; F = ŷ без поправки. Нижняя граница фильтра — минимум цели обучения якоря; карточка пишет «после Д4 min > 0», но замена Д4 применена к регрессорам, не к цели (в панели 4 строки с целью RV ≤ 0 на full); на записанных якорях минимум положителен (см. диагностику).",
              "Допуск ступени проверялся кодом `walk.admission` по составу ступени (k ≤ 2, члены d, w, m, J), PIT-защите якорей (`PitError`), конечности и положительности прогнозов dev и регистрации; пороги устойчивости В2 не применялись (вопрос В2 карточки, умолчание «нет»); ответов владельца на В1–В3 нет — действуют умолчания карточки (1а и 1б могут быть выбраны).",
              "Независимая проверка и заморозка FIX не выполнялись (запрещены заданием); тесты писал автор кода — тестировщика отдельного не было."]


def cmd_out() -> list:
    if not VYBOR.exists():
        raise SystemExit("нет VYBOR.md: таблицы пишутся после записи выбора")
    t = build()
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        t[f].to_csv(S.DOCS / f, index=False)
    (S.DOCS / "REZULTAT.md").write_text(rezultat(t), encoding="utf-8")
    return [f"записано: {', '.join(FILES)}, REZULTAT.md"]


def check() -> list:
    """Только чтение: каждый CSV пересобирается из рядов и совпадает с файлом; REZULTAT.md равен пересборке."""
    t, bad = build(), []
    for f in FILES:
        p = S.DOCS / f
        if not p.exists():
            bad.append(f"{f}: нет файла")
            continue
        new, old = t[f], pd.read_csv(p)
        if list(new.columns) != list(old.columns) or len(new) != len(old):
            bad.append(f"{f}: состав не совпал")
            continue
        for c in new.columns:
            if new[c].dtype.kind == "f":
                if not ((new[c] - old[c]).abs().fillna(0) < 1e-12).all() or (new[c].isna() != old[c].isna()).any():
                    bad.append(f"{f}: столбец {c} расходится с пересчётом")
            elif not (new[c].astype(str).to_numpy() == old[c].astype(str).to_numpy()).all():
                bad.append(f"{f}: столбец {c} расходится с пересчётом")
    r = S.DOCS / "REZULTAT.md"
    if not r.exists() or r.read_text(encoding="utf-8") != rezultat(t):
        bad.append("REZULTAT.md: нет или отличается от пересборки")
    return bad
