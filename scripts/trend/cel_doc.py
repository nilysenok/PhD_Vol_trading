"""Т-004, Л19: генерация CEL_KRUG1.md из реестра, сохранённых рядов лучших точек и `cel/dannye.json`; ручной текст выводов — `cel/vyvody_krug1.md`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402

DOC = R.CEL.parent / "CEL_KRUG1.md"
DANNYE = R.CEL / "dannye.json"
VYVODY = R.CEL / "vyvody_krug1.md"
YEARS = range(2015, 2022)
SIDES = {"LS": "длинные и короткие", "L": "только длинные"}
FILT = {"f0": "без фильтра", "own": "свой тренд", "mkt": "рынок"}


def pct(x):
    return f"{100 * x:.1f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def point_row(r):
    return [r["name"], r["tf"], f"{r['sharpe']:.3f}", f"{r['ret']:.2f}", f"{r['expo']:.1f}", f"{r['tpy']:.1f}", f"{r['dd']:.1f}", f"{r['wr']:.1f}",
            pct(r["lag_sharpe"]), pct(r["lag_ret"]), pct(r["lag_dd"]), pct(r["lag_wr"]), pct(r["mera"]), pct(r["K"]),
            f"{r['sharpe_h1']:.3f} / {r['sharpe_h2']:.3f}", f"{r['sharpe_next']:.3f}", f"{r['ret_next']:.2f}"]


HEAD = ["точка", "tf", "Шарп", "дох. %/год", "экспоз. %", "сделок/год", "просадка %", "приб. дней %", "отст. Шарп %", "отст. дох. %", "отст. просадка %",
        "отст. приб. %", "мера %", "K %", "Шарп 2015–18 / 2019–21", "Шарп next", "дох. next %"]


def by_year(name, root=R.CEL):
    """Шарп по годам 2015–2021 и за окно — по сохранённому дневному ряду точки (close)."""
    wc, _ = R.load_series(root / name / "daily.parquet")
    kr = D.read_rate("razrabotka")
    out = [M.sharpe(wc, M.rows_of(wc, f"{y}-01-01", f"{y}-12-31"), kr) for y in YEARS]
    return out + [M.sharpe(wc, M.rows_of(wc, *R.WIN["full"]), kr)]


def families(df, strat):
    g = df[df["strat"] == strat].groupby(["tf", "sides", "filt"])
    rows = [[tf, SIDES[s], FILT[f], len(x), int(x["admitted"].sum()), pct(x["mera"].median()), pct(x["mera"].min()), pct(x["K"].min())]
            for (tf, s, f), x in g]
    return table(["tf", "стороны", "фильтр", "точек", "допущено", "медиана меры %", "лучшая мера %", "лучший K %"], rows)


def marginals(df):
    lines = []
    for strat in ("S3", "S4"):
        d = df[df["strat"] == strat]
        for col, ru in (("tf", "таймфрейм"), ("sides", "стороны"), ("filt", "фильтр")):
            m = d.groupby(col)["mera"].median()
            a = d.groupby(col)["admitted"].mean()
            lines.append(f"- {strat}, {ru}: " + "; ".join(f"{k} — медиана меры {pct(m[k])} %, допущено {100 * a[k]:.0f} %" for k in m.index))
    return "\n".join(lines)


def render(df, dannye, vyvody, root=R.CEL):
    nm = R.named(df)
    out = ["# CEL_KRUG1 — круг 1, разработка 2015–2021 (Т-004; генерируется `scripts/trend/cel.py`, не править руками)", "",
           f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021; точек {len(df)} (реестр `cel/reestr.csv`). "
           "Ворота НЕ открывались (`cel/vorota.csv`). Шарп — избыточный, портфель 1/17, ставка — фактическая ключевая (см. «Данные»). Проценты — доли цели, не bps.", "",
           "## Названные варианты (по правилу карточки, только по разработке)", ""]
    rows = []
    for role, (a, b) in nm.items():
        for n in (a, b):
            rows.append([role] + point_row(df[df["name"] == n].iloc[0]))
    out += [table(["роль"] + HEAD, rows), ""]
    out += [f"- {role}: не назван — {R.absent_reason(df, role)}." for role in R.ROLES if role not in nm]
    out += ["- Выбор — по K среди допущенных; при равенстве K — проще (меньше условий: фильтр, короткие), затем меньший номер.", ""]
    for strat in ("S3", "S4"):
        top = df[df["name"].isin(R.top_names(df, strat, 15))].set_index("name").loc[R.top_names(df, strat, 15)].reset_index()
        out += [f"## {strat}: 15 лучших по K допущенных точек", "", table(HEAD, [point_row(r) for _, r in top.iterrows()]), ""]
    out += ["## Семейства (tf × стороны × фильтр)", ""]
    for strat in ("S3", "S4"):
        out += [f"### {strat}", "", families(df, strat), ""]
    out += ["## Маргинальные медианы", "", marginals(df), ""]
    names = sorted({n for pair in nm.values() for n in pair})
    yrs = [[n] + [f"{v:.3f}" for v in by_year(n, root)] for n in names]
    out += ["## Шарп по годам (close; по сохранённым рядам)", "", table(["точка"] + [str(y) for y in YEARS] + ["2015–2021"], yrs), ""]
    out += ["## Данные и правила", "", dannye_text(dannye), ""]
    out += ["## Что лучше и хуже по разработке и почему", "", vyvody.strip() if vyvody else "(текст выводов — `cel/vyvody_krug1.md`, ещё не написан)", ""]
    return "\n".join(out)


def dannye_text(d):
    c = d["consistency"]
    yr = "; ".join(f"{y}: {100 * v:.0f} %" for y, v in c["by_year"].items())
    return "\n".join([
        f"- Дневное закрытие против последнего часового закрытия дня: совпадений {100 * c['share_same']:.2f} % из {c['both']} пар (бумага, день); дней только в дневных — {c['only_daily']}, "
        f"только в часовых — {c['only_hourly']}. Доля совпадений по годам — {yr}. Относительное расхождение: 95-й процентиль {100 * c['rel_p95']:.2f} %, 99-й {100 * c['rel_p99']:.2f} %, "
        f"максимум {100 * c['rel_max']:.2f} %; больше 1 % — {c['n_over_1pct']} дней. Худшие: " + "; ".join(c["worst"]) + ". Сигналы D берут дневные закрытия, H1/H4 — часовые; "
        "дневное закрытие входит только в фильтр SMA 200.",
        "- H4: блоки по 4 часовых бара внутри дня по порядку баров; последний блок дня короче (при 9 часовых барах 10…18 — три блока: 4, 4, 1).",
        f"- IMOEX: последнее закрытие дня из 10-минутных свечей с {d['imoex_first']}; SMA 200 — по 200 дневным закрытиям, поэтому рыночный фильтр определён с {d['imoex_sma_from']}. "
        f"Свой фильтр определён с {d['own_sma_from']} (бары с июня 2014); до этого точки с фильтром вне рынка.",
        f"- Ставка разработки: `{d['rate_source']}` (ряд владельца `fastbt/rates/key_rate_cbr_vladelec.csv` начинается 18.12.2017 и 2015–2017 не покрывает); на общих датах 2017-12-18 … 2021-12-30 "
        f"максимальное расхождение рядов {d['rate_maxdiff']:.4f} (доля годовых).",
        "- Позиция точки на воротах считается на данных до 2026-02-03 с прогревом на истории; здесь не использовалась.",
    ])


def build(df, root=R.CEL):
    dannye = json.loads((root / "dannye.json").read_text(encoding="utf-8"))
    vy = (root / "vyvody_krug1.md").read_text(encoding="utf-8") if (root / "vyvody_krug1.md").exists() else ""
    return render(df, dannye, vy, root)
