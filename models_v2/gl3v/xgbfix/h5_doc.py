"""Лист H5: документы пакета (карточка `KARTOCHKA_XL6K1.md`, `ZAMOROZKA.md`, `ZAMOROZKA.json`) собираются только из csv `h5_*.csv`. Числа в тексте — из таблиц; вписанных руками нет.
Слова «лучше / хуже» и знак разницы берутся из знака `rel_pct` (отрицательная — XL6·К1 лучше), значимость — из односторонних p (порог 0,05) (mutations № 125, 140).
"""
from __future__ import annotations

import csv
import io
import json

from models_v2.gl3v.xgbfix import h5_pack as P  # абсолютный импорт: копия модуля во временном каталоге (мутанты тестов) загружается без пакета

REPRO = ("Побитная воспроизводимость рядов зависит от файла порядка строк (он задаёт порядок строк обучения и тем самым subsample XGBoost) и от версии xgboost; "
         "при замене любого из них ряды могут отличаться (проверка H5, разделы 2 и 7 `VERIFY_H5.md`); критерий сохранности — sha256 рядов (раздел 3 `ZAMOROZKA.md`).")
NAMES = {"XL6K1": "XL6·К1", "XL6K0": "XL6·К0", "I5K1": "UPR8.XG5.I5·К1", "D1K1": "T2S2.D1·К1", "K2K1": "T2S5.K2·К1 (база В2)"}
WLAB = {"dev": "dev (t⁺ ≤ 31.12.2021)", "full": "full основное (даты прогноза 2017–2025)", "full_strict": "full строгое (дата цели ≤ 31.12.2025)", "y2019": "2019", "y2022_2025": "2022–2025"}
ALPHA = 0.05
ID = "LAD.XG5.XL6.К1"


def parse(text: str) -> list:
    return list(csv.DictReader(io.StringIO(text)))


def fm(x, nd: int = 4) -> str:
    """Число с десятичной запятой; пусто — «—» (ряда нет)."""
    return "—" if x in ("", None) else f"{float(x):.{nd}f}".replace(".", ",")


def sg(x, nd: int = 3) -> str:
    return "—" if x in ("", None) else f"{float(x):+.{nd}f}".replace(".", ",")


def tab(head: list, rows: list) -> list:
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731  — «|» внутри ячейки (ключ матрицы) не должен делить столбец
    return ["| " + " | ".join(map(esc, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(esc, r)) + " |" for r in rows]


def word(rel, p1, p_rev) -> str:
    """Формулировка по знаку и односторонним p: «лучше / хуже» — только при p < 0,05, иначе «различие не значимо» с численным знаком."""
    if rel in ("", None) or p1 in ("", None):
        return "ряда нет"
    rel, p1, p_rev = float(rel), float(p1), float(p_rev)
    if p1 < ALPHA:
        return "XL6·К1 лучше (p < 0,05)"
    if p_rev < ALPHA:
        return "XL6·К1 хуже (p < 0,05)"
    return "различие не значимо; численно " + ("XL6·К1 лучше" if rel < 0 else "XL6·К1 хуже")


def pick(rows: list, **kw) -> dict:
    hit = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(hit) == 1, f"{kw}: строк {len(hit)}"
    return hit[0]


def kv(T: dict, key: str) -> str:
    return pick(T["h5_summary.csv"], key=key)["value"]


def s_windows(T: dict) -> list:
    W, ws = T["h5_windows.csv"], ("dev", "full", "full_strict", "y2019", "y2022_2025")
    ln = ["## 3. Числа: окна и два усреднения", "", "Шкала О, h = 5, QLIKE проекта; М17 — среднее по 17 бумагам от средней потери бумаги в окне; D1 — среднее годовых потерь пулом. Ряд версии — среднее потерь трёх зёрен.", ""]
    for key, ttl in (("m17", "М17"), ("d1", "D1")):
        ln += [f"**{ttl}**", ""] + tab(["Версия"] + [WLAB[w] for w in ws], [[NAMES[s]] + [("нет ряда" if pick(W, series=s, window=w)["note"] else fm(pick(W, series=s, window=w)[key])) for w in ws] for s in NNAMES()]) + [""]
    xs, xf = pick(W, series="XL6K1", window="full_strict"), pick(W, series="XL6K1", window="full")
    cut = int(xf["n_rows"]) - int(xs["n_rows"])
    ln += [f"Строк (XL6·К1): dev {pick(W, series='XL6K1', window='dev')['n_rows']}, full основное {xf['n_rows']}, full строгое {xs['n_rows']}, 2019 {pick(W, series='XL6K1', window='y2019')['n_rows']}, 2022–2025 {pick(W, series='XL6K1', window='y2022_2025')['n_rows']}.",
           f"Основное full включает {cut} пар (последние даты 2025 года × 17 бумаг) с датой цели в январе 2026 (Ж-348 п. 1: оставить «по дате прогноза»); строгое full их не содержит — цифра показывается рядом. Обе — в таблицах выше.", ""]
    return ln


def NNAMES() -> tuple:
    return ("XL6K1", "XL6K0", "I5K1", "D1K1", "K2K1")


def ycell(Y: list, s: str, w: str, y: int) -> list:
    """Две ячейки года: потеря пулом и М17 года; у ряда без файлов — «нет ряда» в обеих."""
    hit = [r for r in Y if r["series"] == s and r["window"] == w and r["year"] == str(y)]
    return [fm(hit[0]["loss_pooled"]), fm(hit[0]["m17_year"])] if hit else ["нет ряда", "нет ряда"]


def s_years(T: dict) -> list:
    Y, ln = T["h5_years.csv"], ["## 4. По годам", "", "У каждого года две графы: потеря пулом (слагаемое D1) и М17 года. Итоговые строки — D1 и М17 окна (раздел 3).", ""]
    for w in ("full", "full_strict"):
        ss = ("XL6K1", "I5K1", "D1K1")
        head = ["Год"] + [x for s in ss for x in (f"{NAMES[s]}: пулом", "М17 года")]
        rows = [[y] + [c for s in ss for c in ycell(Y, s, w, y)] for y in range(2017, 2026)]
        W = T["h5_windows.csv"]
        rows.append(["итог окна: D1 | М17"] + [c for s in ss for c in (["нет ряда"] * 2 if pick(W, series=s, window=w)["note"] else [f"D1 {fm(pick(W, series=s, window=w)['d1'])}", f"М17 {fm(pick(W, series=s, window=w)['m17'])}"])])
        ln += [f"**{WLAB[w]}**", ""] + tab(head, rows) + [""]
    return ln + s_target2019(T)


def s_target2019(T: dict) -> list:
    """Цель таблицы «тест 2019» (h5) и факт 2019 года рядом, без оценок: М17 года и годовое значение пулом, окно full; цель — из `h5_summary.csv`."""
    from models_v2.gl3v.xgbfix import h5_doc2 as D2  # noqa: PLC0415
    Y, tg = T["h5_years.csv"], kv(T, "target_test2019")
    cell = lambda s, k: pick(Y, series=s, window="full", year="2019")[k]  # noqa: E731
    row = lambda s: [NAMES[s], fm(cell(s, "m17_year")), fm(cell(s, "loss_pooled"))]  # noqa: E731
    return ["**Цель «тест 2019» (h = 5) и факт 2019 года**", "", f"Цель: {fm(tg, 3)} (источник: {kv(T, 'target_test2019_source')}). Метрика цели в источнике не названа, поэтому рядом обе графы 2019 года (окно full, год даты прогноза 2019): М17 года и потеря пулом.", ""] \
        + tab(["Ряд", "М17 года", "пулом (слагаемое D1)"], [["цель теста 2019", fm(tg, 3), fm(tg, 3)]] + [row(s) for s in ("XL6K1", "I5K1", "D1K1")]) \
        + ["", *[f"- {NAMES[s]}: {D2.target_line(cell(s, 'm17_year'), tg)} (М17 года); {D2.target_line(cell(s, 'loss_pooled'), tg)} (пулом)." for s in ("XL6K1", "I5K1", "D1K1")], ""]


def s_tickers(T: dict) -> list:
    R, ln = T["h5_tickers.csv"], ["## 5. По бумагам", "", "Средняя потеря бумаги за окно (из неё складывается М17); доля — вклад бумаги в сумму потерь, %; ранг — место среди 17 по потере XL6·К1 (1 — наименьшая); «против» — 100·(XL6·К1 / ряд − 1), отрицательное — XL6·К1 лучше. Строгое full — в `h5_tickers.csv`.", ""]
    for w in ("dev", "full"):
        rows = [[r["ticker"], fm(r["XL6K1"]), fm(r["share_pct"], 2), r["rank"], fm(r["I5K1"]), sg(r["vs_i5_pct"]), fm(r["D1K1"]), sg(r["vs_d1_pct"])] for r in R if r["window"] == w]
        ln += [f"**{WLAB[w]}**", ""] + tab(["Бумага", "XL6·К1", "доля, %", "ранг", "I5·К1", "против I5, %", "D1·К1", "против D1, %"], rows) + [""]
    return ln


def s_complexity(T: dict) -> list:
    k = lambda x: kv(T, x)  # noqa: E731
    C = [r for r in T["h5_complexity.csv"] if r["series"] == "XL6K1"]
    ln = ["## 6. Сложность", "", f"- Входы ({k('n_inputs')}): {k('inputs').replace('+', ', ')}; глубина {k('depth')} (пни); потолок деревьев {k('tree_cap')}.",
          f"- Обучений за dev: {k('trainings_dev')} (якоря 2017–2021 × зёрна {k('seeds').replace('+', ', ')}); за full различных {k('trainings_full_distinct')} (якоря {k('anchors')}); из добавки {k('trainings_add_new')} новых и {k('trainings_add_recheck_2021')} повторных обучений 2021 года (сверка детерминизма, в счёт не входят).",
          f"- Деревьев на модель: среднее {fm(k('trees_mean'), 1)}, от {k('trees_min')} до {k('trees_max')} (по различным обучениям); на dev среднее {fm(k('trees_mean_dev'), 1)}; листьев на модель: среднее {fm(k('leaves_mean'), 1)}, от {k('leaves_min')} до {k('leaves_max')}.",
          f"- Время обучения записано в служебных json рядов: сумма по dev {fm(k('fit_sec_sum_dev'), 3)} с, по различным обучениям full {fm(k('fit_sec_sum_full_distinct'), 3)} с (`fit_sec`, поток 2).",
          f"- Для сравнения `UPR8.XG5.I5·К1`: моделей на dev {k('i5_models_dev')}, деревьев в среднем {fm(k('i5_trees_mean_dev'), 1)}, листьев {fm(k('i5_leaves_mean_dev'), 1)}; входов {k('i5_n_inputs')} (по total_gain).", "",
          "Деревья / листья по якорям и зёрнам (различные обучения; для 2021 — обучение стадии dev):", ""]
    yrs = sorted({int(r["anchor"]) for r in C})
    seeds = sorted({r["seed"] for r in C})
    rows = []
    for a in yrs:
        cells = []
        for s in seeds:
            x = [r for r in C if int(r["anchor"]) == a and r["seed"] == s and (r["stage"] == "dev" or a > 2021)]
            cells.append(f"{x[0]['trees']} / {x[0]['leaves']}" if x else "—")
        rows.append([a] + cells)
    return ln + tab(["Якорь"] + [f"зерно {s}: деревьев / листьев" for s in seeds], rows) + [""]


def s_dm(T: dict) -> list:
    D = T["h5_dm.csv"]
    ln = ["## 7. Сравнение с `UPR8.XG5.I5` (КЛ1) и `T2S2.D1` (КЛ1)", "",
          "Разница, % = 100·(М17 XL6·К1 / М17 базы − 1) на общих строках (дата × бумага); отрицательная — XL6·К1 лучше. DM — `stat.core.dm_m17` (Ньюи — Уэст, Бартлетт, поправка HLN; D_t = дневной ряд средней по 17 бумагам разности потерь). "
          "p1 — односторонний (H1: XL6·К1 лучше), p обр. — односторонний обратной гипотезы, p двуст. — двусторонний. Основная строка — full; остальные окна справочно, 2019 — один год (мало наблюдений).", ""]
    rows = []
    for r in D:
        rows.append([NAMES[r["ref"]], WLAB[r["window"]], r["n_rows"] or "—", fm(r["m17_a"]), fm(r["m17_b"]), sg(r["rel_pct"]), fm(r["dm_hln"], 3), fm(r["p1"]), fm(r["p_rev"]), fm(r["p_two"]), word(r["rel_pct"], r["p1"], r["p_rev"]) + (f"; {r['note']}" if r["note"] and r["p1"] else "")])
    return ln + tab(["База", "Окно", "строк", "М17 XL6·К1", "М17 базы", "разница, %", "DM (HLN)", "p1", "p обр.", "p двуст.", "вывод"], rows) + [""]


def s_b2(T: dict) -> list:
    B, R = T["h5_b2.csv"], T["h5_b2_reject.csv"]
    ln = ["## 8. Критерий В2 (`lestnicy/XG5/rezultat/RESHENIE.csv`, пересчёт из рядов)", "", f"- Решение лестницы: {R[0]['text']}.", "- Отвергнутые ниже ступени (из `RESHENIE.csv`):"]
    ln += [f"  - {r['text']}" for r in R[1:]] + ["", "Условия В2 против базы `T2S5.K2` (КЛ1) — пересчёт из рядов и запись `STUPENI.csv`:", ""]
    nd = lambda r: 4 if r["item"].startswith(("М17", "ворота", "цель")) else 0 if r["item"].startswith(("бумаг", "лет", "порог бумаг", "порог лет", "В2")) else 3  # noqa: E731
    rows = [[r["item"], fm(r["recomputed"], nd(r)), fm(r["recorded"], nd(r)) if r["recorded"] not in ("", "да") else r["recorded"] or "—", {"True": "да", "False": "НЕТ"}.get(r["match"], "—")] for r in B]
    return ln + tab(["Показатель", "пересчёт", "запись лестницы", "совпало"], rows) + [""]


def status_line(T: dict) -> str:
    """Строка статуса карточки: вердикт независимой проверки (`h5_verify.csv`) и шаги, остающиеся до заморозки (`h5_gotovnost.csv`); текста о «проверке впереди» нет."""
    by = lambda k: [r["text"] for r in T["h5_verify.csv"] if r["kind"] == k]  # noqa: E731
    verdict, f = (by("verdict") or [""])[0], (by("file") or [""])[0]
    left = [r["step"] for r in T["h5_gotovnost.csv"] if r["status"] != "выполнено"]
    chk = (f"независимая проверка H5 проведена: `{f}`, вердикт проверяющего — «{verdict}» (разбор — `ZAMOROZKA.md`, раздел 8)" if verdict
           else "файл независимой проверки H5 отсутствует или вердикт не распознан: проверка не учтена")
    rest = f"до заморозки остаётся: шаги {', '.join(left)} таблицы готовности (`ZAMOROZKA.md`, разделы 6 и 9)" if left else "по таблице готовности до заморозки ничего не остаётся"
    return f"Статус: оформление и сухая проверка готовности; разработка, после аудита лестницы; {chk}; {rest}."


def card(T: dict) -> str:
    ln = [f"# Карточка ступени XGBoost h = 5 `{ID}` — оформление к заморозке (лист H5)", "",
          status_line(T) + " Принятие — решение владельца (X-001 п. 1; Ж-348 п. 4: «принять XL6·К1 при следующей заморозке»). "
          "Выпуск FIX не делается. Модель не менялась и не переобучалась.", "",
          "Все числа ниже — из csv этого каталога (`h5_*.csv`), записанных `python3 -m models_v2.gl3v.xgbfix.h5_main --write`; `--check` пересобирает таблицы из рядов и сверяет, ничего не пишет.", "",
          "## 1. Что это", "", f"Ступень лестницы упрощения XGBoost h = 5 (`docs/plany/lestnicy/XG5/LESTNICA.md`): `{ID}` = ряд `LEST.XG5.XL6_{{dev,add}}_s{{42,43,44}}` + калибровка КЛ1; тот же ряд без калибровки — `LAD.XG5.XL6.К0`. "
          "Буква «К» в id — кириллическая (как в реестре).", "",
          "## 2. Спецификация", ""] + tab(["Параметр", "Значение", "Источник"], [[r["parameter"], r["value"], f"`{r['source']}`"] for r in T["h5_spec.csv"]]) + [""]
    from models_v2.gl3v.xgbfix import h5_doc2 as D2  # noqa: PLC0415  — разделы круга 2; ленивый импорт: h5_doc2 сам импортирует этот модуль
    ln += s_windows(T) + s_years(T) + s_tickers(T) + s_complexity(T) + s_dm(T) + s_b2(T) + D2.s_replace(T)
    ld = [r for r in T["h5_dm.csv"] if r["ref"] == "D1K1"]
    ln += ["## 10. Оговорки", "", f"- Окно full основное — по дате прогноза, как в выпуске R14; строгое — по дате цели (раздел 3). Решение владельца Ж-348 п. 1 сохранено.",
           "- `GATES_R.md` лестницы написан после расчёта (отступление от `polnota.md` п. 1, раскрыто в самом файле); `code_sha` лестницы не покрывал `run.py` и `report.py` — расширенный sha — в `ZAMOROZKA.md`."]
    if any(not r["p1"] for r in ld):  # пустой p1 = ряда нет (note у посчитанных окон — «справочно»)
        ln += ["- **Ряд `T2S2.D1` (КЛ1) отсутствует в этой копии** (`data/regen/gl3v/U/T2S2/D1_h5_s{42,43,44}.parquet`): сравнение с D1 в разделах 3–5 и 7 не посчитано (пустые ячейки), оценок вместо него нет. Пересборка — `h5_main --write` после появления файлов."]
    return "\n".join(ln) + "\n"


def vs_i5(T: dict) -> str:
    """Разница XL6·К1 к I5·К1 по окнам dev, full, 2019 — все числа, не только выгодное (p1 — односторонний, p2 — двусторонний)."""
    from models_v2.gl3v.xgbfix import h5_doc2 as D2  # noqa: PLC0415
    d = lambda w: pick(T["h5_dm.csv"], ref="I5K1", window=w)  # noqa: E731
    return "; ".join(f"{D2.SHORT[w]} {sg(d(w)['rel_pct'])} % (p1 {fm(d(w)['p1'])}, p2 {fm(d(w)['p_two'])})" for w in ("dev", "full", "y2019"))


def spec_rows(T: dict) -> list:
    from models_v2.gl3v.xgbfix import h5_doc2 as D2  # noqa: PLC0415
    W, B, R = T["h5_windows.csv"], T["h5_b2.csv"], T["h5_b2cmp.csv"]
    g = lambda s, w, k: pick(W, series=s, window=w)[k]  # noqa: E731
    dec = (f"Ж-348 п. 4, LESTNICA.md (В2): {ID} (4 входа rv_d0, rv_w0, rv_m0, jump; аддитивные пни; потолок {kv(T, 'tree_cap')} деревьев с ранней остановкой; три зерна; переобучение раз в год; КЛ1): М17 dev {fm(g('XL6K1', 'dev', 'm17'))}, "
           f"full {fm(g('XL6K1', 'full', 'm17'))} (строгое {fm(g('XL6K1', 'full_strict', 'm17'))}); потеря {sg(pick(B, item='потеря dev к K2, %')['recomputed'])} % против базы T2S5.K2; бумаг {fm(pick(B, item='бумаг ≤ 1,0 % (из 17)')['recomputed'], 0)} из 17, "
           f"лет {fm(pick(B, item='лет ≤ 1,0 % (из 5)')['recomputed'], 0)} из 5, кризис {sg(pick(B, item='кризис 2020-02…04 к K2, %')['recomputed'])} %; В2 у XL6·К1 — {D2.fail_text(R, 'XL6K1')}; у I5·К1 — {D2.fail_text(R, 'I5K1')}; "
           f"против I5·К1: {vs_i5(T)}; карточка docs/plany/xgb/h5/KARTOCHKA_XL6K1.md")
    return [{"h": "5", "team": "T2", "model": "XGBoost", "role": "extra:прежняя простая и рекомендованная (вытеснена LAD.XG5.XL6.К1 по Ж-348 п. 4)", "series_id": "UPR8.XG5.I5", "kl": "KL1", "rec": "нет", "source": "patch",
             "decision": f"версия остаётся в манифесте отдельной строкой; XL6·К1 против неё: {vs_i5(T)}; {D2.conf_phrase(T['h5_dm.csv'])}"},
            {"h": "5", "team": "T2", "model": "XGBoost", "role": "simple", "series_id": ID, "kl": "KL1", "rec": "да", "source": "new", "decision": dec}]


def num_stub(T: dict) -> dict:
    W = T["h5_windows.csv"]
    g = lambda s, w, k: float(pick(W, series=s, window=w)[k])  # noqa: E731
    return {"m17_dev_raw": g("XL6K0", "dev", "m17"), "m17_full_raw": g("XL6K0", "full", "m17"), "d1_dev_raw": g("XL6K0", "dev", "d1"), "d1_full_raw": g("XL6K0", "full", "d1"),
            "m17_dev": g("XL6K1", "dev", "m17"), "m17_full": g("XL6K1", "full", "m17"), "d1_dev": g("XL6K1", "dev", "d1"), "d1_full": g("XL6K1", "full", "d1"), "m17_full_strict": g("XL6K1", "full_strict", "m17")}


def series_split(T: dict) -> tuple:
    """Ряды XL6: ({путь: sha256} только parquet, {путь: sha256} служебные json) — отдельные ключи, как `series` манифеста выпуска (класс № 223 а)."""
    xs = [r for r in T["h5_sha.csv"] if r["of"] == "XL6"]
    return {r["path"]: r["sha256"] for r in xs if r["path"].endswith(".parquet")}, {r["path"]: r["sha256"] for r in xs if r["path"].endswith(".json")}


def files_by_window(T: dict) -> dict:
    """`files_by_window` в формате манифеста выпуска (`FIX_h5.json`): по окну и зерну — список файлов parquet; dev = [dev], full = [dev, add] (склейка по строкам, `stat.series.version_frames`)."""
    par, _ = series_split(T)
    seeds = [int(x) for x in kv(T, "seeds").split("+")]
    one = lambda st, s: [p for p in sorted(par) if p.endswith(f"_{st}_s{s}.parquet")]  # noqa: E731
    out = {"dev": [one("dev", s) for s in seeds], "full": [one("dev", s) + one("add", s) for s in seeds]}
    assert all(len(g) == (1 if w == "dev" else 2) for w, gs in out.items() for g in gs), "files_by_window: у каждого зерна один файл dev и (для full) один файл добавки"
    return out


def zam_json(T: dict) -> str:
    sha, code = T["h5_sha.csv"], T["h5_code.csv"]
    par, meta = series_split(T)
    doc = {"id": ID, "id_registry": {"К0": "LAD.XG5.XL6.К0", "К1": ID}, "id_note": "буква «К» кириллическая (U+041A), как в REESTR.csv и рядах", "h": 5, "kl": "KL1", "team": "T2", "model": "XGBoost",
           "role_proposal": {"simple_and_recommended": ID, "replaces": "UPR8.XG5.I5 (остаётся отдельной строкой, роль extra)", "exact": "T2S2.D1 (без изменений)"},
           "registry": T["h5_reestr.csv"], "series": par, "series_meta": meta, "files_by_window": files_by_window(T), "n_inputs": int(kv(T, "n_inputs")),
           "numbers_source": "пересчёт из рядов LAD.XG5.XL6.К1 (зёрна 42, 43, 44; dev + добавка 2022–2025; КЛ1 — `kal.calc` по закрытым парам; `lest_xg5.frames.final`)",
           "comparators": [{"of": r["of"], "path": r["path"], "sha256": r["sha256"], "status": r["status"]} for r in sha if r["of"] != "XL6"],
           "code_sha_old": kv(T, "code_sha_old"), "code_sha_old_equals_manifest": kv(T, "code_sha_old") == kv(T, "code_sha_manifest"), "code_sha_ext": kv(T, "code_sha_ext"), "code_files": code,
           "numbers": num_stub(T), "fix_spec_rows": spec_rows(T),
           "code_sha_closure": kv(T, "code_sha_closure"), "closure_entries": kv(T, "closure_entries").split(" + "), "code_files_closure": T["h5_closure.csv"],
           "x0_order": {"path": kv(T, "x0_order_path"), "sha256": kv(T, "x0_order_sha256")}, "xgboost_version": kv(T, "xgboost_version"), "reproducibility_note": REPRO,
           "verify_status_row": {"объект": ID, **P.status_row(T["h5_verify.csv"])},
           "readiness": T["h5_gotovnost.csv"]}
    return json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def notes_data(T: dict, ready: list) -> str:
    """Замечание о рядах сравнения и проверке лестницы — по состоянию csv (в копии есть ряд D1 или нет), не вписанным текстом."""
    no = any(not r["p1"] for r in T["h5_dm.csv"] if r["ref"] == "D1K1")
    n = int(kv(T, "d1_series_symlinks"))
    chk = next(r for r in ready if r["step"] == "5")
    if no:
        return "- Ряд `T2S2.D1` и `data/regen/features_pit_v3.parquet` отсутствуют в этой копии: сравнение с D1 пусто («ряда нет»), `lest_xg5.run --check` и часть тестов лестницы в ней красные по этой причине (не по причине модели); пересборка пакета — после появления файлов."
    return (f"- Ряд `T2S2.D1` (`D1_h5_s{{42,43,44}}`) в этой копии есть, сравнение с ним посчитано (разделы 3–5, 7 карточки); файлы `D1_h5_s*.parquet` в копии — символьные ссылки на другую копию проекта ({n} из 3), sha256 — по содержимому. "
            f"Шаг 5 таблицы раздела 6: {chk['status']} — {chk['evidence']}.")


def s_state(ready: list) -> list:
    """Раздел «что готово и что остаётся дирижёру основной линии» — из статусов таблицы готовности."""
    done = [r for r in ready if r["status"] == "выполнено"]
    left = [r for r in ready if r["status"] != "выполнено"]
    ln = ["## 9. Что готово и что остаётся дирижёру основной линии при выпуске", "", "**Готово** (шаги раздела 6, статус «выполнено»):", ""] + [f"- шаг {r['step']}: {r['what']}" for r in done]
    ln += ["- сравнение с `UPR8.XG5.I5` и `T2S2.D1` (КЛ1): разница % и DM по пяти окнам — `h5_dm.csv`, раздел 7 карточки;", "- заготовки строк раздела 5 (наложение `FIX_R<N>_SPEC.csv`, числа версии, строка `VERIFY_STATUS_ITOG.csv`) собраны из csv пакета.", "",
           "**Остаётся** (в файлы выпуска этим листом не вносилось; вносит дирижёр основной линии при выпуске):", ""] + [f"- шаг {r['step']}: {r['what']} — {r['evidence']}" for r in left]
    ln += ["- заготовки раздела 5 вносятся в `FIX/FIX_R<N>_SPEC.csv`, `KAL/KAL_OSN.csv` или `FIX_READY.md` и `VERIFY_STATUS_ITOG.csv` целиком из этого файла (машинная копия — `ZAMOROZKA.json`); время строки `VERIFY_STATUS_ITOG.csv` — при записи (раздел 5);",
           "- решение о принятии ступени — владельца (X-001 п. 1; Ж-348 п. 4); независимая проверка H5 — отдельным агентом (PRAVILA п. 0.11, раздел 1);", "- обработчик версии в `common/fix_h_r4.NEW` — вне владения листа H5.", ""]
    return ln


def verify_line(T: dict) -> str:
    """Строка `VERIFY_STATUS_ITOG.csv` (5 полей, csv-кавычки) из `h5_verify.csv`."""
    s, out = P.status_row(T["h5_verify.csv"]), io.StringIO()
    csv.writer(out, lineterminator="").writerow([ID, s["вердикт"], s["sha256"], s["время"], s["примечание"]])
    return out.getvalue()


def s_closure(T: dict) -> list:
    """Замыкание кода, файл порядка строк, версия xgboost: что покрыто и от чего зависит побитная воспроизводимость (из `h5_closure.csv`, `h5_summary.csv`)."""
    C = T["h5_closure.csv"]
    new = [r["file"] for r in C if r["in_ext"] != "1"]
    t2 = [f for f in new if f.startswith("models_v2/gl3v/t2/")]
    return ["**Замыкание импортов** (замечание проверяющего H5: расширенный sha не покрывал путь обучения): статический разбор `ast` от " + ", ".join(f"`{x}`" for x in kv(T, "closure_entries").split(" + "))
            + f", включая импорты внутри функций и относительные, только файлы `models_v2/gl3v/**` — это верхняя оценка (файл мог бы исполняться не на каждом пути), зато без пропусков; динамические импорты (`importlib`) и файлы данных не видны. "
            f"Всего {len(C)} файлов (`h5_closure.csv`, `code_files_closure` в `ZAMOROZKA.json`); не входили в расширенный sha {len(new)}, среди них " + ", ".join(f"`{x}`" for x in t2) + " (порядок строк `x0_order` и гиперпараметры).", "",
            f"- файл порядка строк: `{kv(T, 'x0_order_path')}`, sha256 `{kv(T, 'x0_order_sha256')}`; версия xgboost: `{kv(T, 'xgboost_version')}`.", f"- {REPRO}",
            "- Перечень и sha256 замыкания — **на момент сборки** (снимок `h5_snap.csv`). Правка основной линией инструментов выпуска `common/fix_h*.py` (они в замыкании через ленивый импорт) после сборки не краснит `--check`: "
            "она выводится строкой в `h5_main --gotovnost` и замечанием `--g4`; правка прочего кода замыкания — ошибка `--g4`.", ""]


def s_verify(T: dict) -> list:
    """Раздел «Независимая проверка»: вердикт, что проверено, что не проверено, замечания — дословно из файла проверки (`h5_verify.csv`), без вписанных чисел."""
    V = T["h5_verify.csv"]
    by = lambda k: [r for r in V if r["kind"] == k]  # noqa: E731
    verdict, f = by("verdict")[0]["text"], by("file")[0]["text"]
    if not verdict:
        return ["## 8. Независимая проверка H5", "", f"Файл проверки `{f}` отсутствует или вердикт в первой строке не распознан: независимая проверка не учтена (вердикт и sha256 не заполнены).", ""]
    ln = ["## 8. Независимая проверка H5", "", f"Файл: `{f}`; sha256 на момент сборки пакета: `{by('sha256')[0]['text']}` (считает генератор; `h5_main --check` сообщает отдельной строкой, если файл изменится). "
          f"Вердикт проверяющего: **{verdict}**. Первая строка файла дословно: «{by('head')[0]['text']}».", "",
          "**Что проверено** — первые абзацы разделов проверки (пересчёт из рядов, переобучение, В2, PIT, пакет) и таблица «число автора — число проверяющего» дословно; полный текст — в файле проверки:", ""]
    for sec in dict.fromkeys(r["section"] for r in V if r["kind"] == "block"):
        ln += [f"*{sec}*", ""] + [f"> {r['text']}" for r in V if r["kind"] == "block" and r["section"] == sec] + [""]
        tb = [r["text"] for r in V if r["kind"] == "table" and r["section"] == sec]
        ln += (tb + [""]) if tb else []
    ln += ["**Что не проверено** (раздел файла проверки дословно):", ""] + [r["text"] for r in by("notchecked")] + [""]
    ln += ["**Замечания проверяющего** (дословно):", ""] + [r["text"] for r in by("remark")] + [""]
    ln += ["Учёт в листе H5 (правки 04.12; гейты — `GATES.md`): замечание 1 — тесты на синтетике ловят двусторонний p = 2·p1 и ворота без буфера; замечание 2 — замыкание импортов, sha файла порядка строк и версия xgboost (раздел 4); "
           "замечание 3 — синтетические тесты окон и зёрен; замечание 4 — имя файла проверки в заготовке (раздел 5) строится из того же файла, регистр точный; замечание 5 — решение владельца (разделы 4 и 7 карточки).", ""]
    return ln


def zam_md(T: dict) -> str:
    sha, code, ready = T["h5_sha.csv"], T["h5_code.csv"], T["h5_gotovnost.csv"]
    st, nm = kv(T, "code_sha_old"), kv(T, "code_sha_manifest")
    ln = [f"# Пакет к заморозке: `{ID}` (XGBoost h = 5) — заготовка, выпуск не делается", "", "Статус: заготовка для дирижёра основной линии (следующая заморозка). Файлы выпуска (`docs/otchety/gl3v/FIX/**`, `REESTR.csv`, `VERIFY_STATUS_ITOG.csv`, `TAB/**`, `STAT/**`) этим листом не правились; "
          "строки ниже — только в этом файле и в `ZAMOROZKA.json` (машинная копия). Решение о принятии — владельца (X-001 п. 1; Ж-348 п. 4).", "",
          "## 1. Идентификация и роль", "", f"- id: `{ID}` (буква «К» кириллическая); пара без калибровки: `LAD.XG5.XL6.К0`. h = 5, КЛ — KL1, команда T2, модель XGBoost.",
          "- Предложение по ролям: простая и рекомендованная — `LAD.XG5.XL6.К1` вместо `UPR8.XG5.I5` (та остаётся отдельной строкой, роль extra); точная `T2S2.D1` остаётся точной.", "",
          "## 2. Реестр: `reg` раньше `res`", ""] + tab(["id", "reg: позиция / время", "res: позиция / время", "reg раньше res", "sha кода reg = res", "sha кода ряда = reg"],
                                                       [[r["id"], f"{r['reg_pos']} / {r['reg_time']}", f"{r['res_pos']} / {r['res_time']}", "да" if r["ok"] == "1" else "НЕТ", "да" if r["same_code_sha"] == "1" else "НЕТ", "да" if r["series_code_sha_eq_reg"] == "1" else "НЕТ"] for r in T["h5_reestr.csv"]]) + [""]
    ln += ["## 3. Ряды XL6 и sha256 (служебные json — рядом)", ""] + tab(["Файл", "sha256", "статус"], [[f"`{r['path']}`", f"`{r['sha256']}`", r["status"]] for r in sha if r["of"] == "XL6"]) + [""]
    ln += ["Ряды сравнения и панель t⁺ (для воспроизведения):", ""] + tab(["Файл", "sha256", "статус"], [[f"`{r['path']}`", f"`{r['sha256']}`" if r["sha256"] else "—", r["status"]] for r in sha if r["of"] != "XL6"]) + [""]
    ln += ["## 4. `code_sha` расчётного кода лестницы", "", f"- прежний (`MANIFEST.json` лестницы; `lest_xg5.spec.code_sha()`): `{st}`; в манифесте лестницы `{nm}`; {'совпали' if st == nm else 'НЕ СОВПАЛИ (код менялся после расчёта)'}.",
           f"- расширенный (то же хэширование + `run.py` и `report.py`): `{kv(T, 'code_sha_ext')}`.",
           f"- по замыканию импортов расчёта ступени: `{kv(T, 'code_sha_closure')}` ({kv(T, 'closure_n_files')} файлов `models_v2/gl3v/**`; построение — раздел ниже).", ""]
    ln += tab(["Файл", "sha256", "в прежнем", "в расширенном"], [[f"`{r['file']}`", f"`{r['sha256']}`", "да" if r["in_old"] == "1" else "нет", "да" if r["in_ext"] == "1" else "нет"] for r in code]) + [""]
    ln += s_closure(T)
    sp = spec_rows(T)
    ln += ["## 5. Заготовки строк (в файлы выпуска не вносятся)", "", "**Наложение `FIX/FIX_R<N>_SPEC.csv`** (`h,team,model,role,series_id,kl,rec,source,decision`; формат `fix_h_s12.apply_overlay`):", "", "```"]
    ln += [",".join([('"' + r[k].replace('"', '""') + '"') if k in ("role", "decision") else r[k] for k in ("h", "team", "model", "role", "series_id", "kl", "rec", "source", "decision")]) for r in sp] + ["```", ""]
    ln += ["**Числа версии** (`KAL/KAL_OSN.csv` или `FIX_READY.md`; поля `fix_h.NUMS`; `_raw` — КЛ0, то есть `LAD.XG5.XL6.К0`):", "", "```"] + [f"{k}: {v!r}" for k, v in num_stub(T).items()] + ["```", ""]
    ln += ["**`VERIFY_STATUS_ITOG.csv`** (`объект,вердикт,sha256,время,примечание`) — строка по независимой проверке H5; вердикт, sha256 файла проверки и примечание собраны генератором из файла проверки, время вносит дирижёр при записи:", "", "```", verify_line(T), "```", ""]
    ln += ["## 6. Сухая проверка готовности (шаги §G `KARTA_VHODOV.md`)", "", "Таблица — **снимок на момент сборки пакета** (`h5_snap.csv`: sha256 прочитанных файлов выпуска и нужные строки, `h5_snap_reestr.csv`): `h5_main --check` живых файлов выпуска не читает "
          "и не краснеет от выпуска (класс № 178 / 215). **Текущее** состояние шагов по живым файлам и изменённые после сборки файлы выпуска и код (в том числе `common/fix_h_src.py`) показывает `h5_main --gotovnost` (только чтение).", ""] \
        + tab(["№", "Шаг", "Статус", "Основание"], [[r["step"], r["what"], r["status"], r["evidence"]] for r in ready]) + [""]
    ln += ["`fix_h --plan 5` не запускался: код `plan()` файлов не пишет (запись — `freeze` и `merge_overlay`), но XL6·К1 в план не входит, пока нет шагов 2, 3, 4, 6; запуск дал бы план прежнего выпуска без этой версии и не проверил бы ничего нового (строка 7 таблицы).", "",
           "## 7. Известные замечания", "", "- Окно 2026: в full основное входят пары с датой прогноза в 2025 году и датой цели в январе 2026 (счёт — раздел 3 карточки); решение владельца Ж-348 п. 1 — оставить «по дате прогноза».",
           "- `GATES_R.md` лестницы написан после расчёта; расширенный `code_sha` покрывает `run.py` и `report.py` (замечание проверяющих `ITOG_V2.md`).",
           notes_data(T, ready), ""]
    from models_v2.gl3v.xgbfix import h5_doc2 as D2  # noqa: PLC0415
    ln += s_verify(T) + s_state(ready) + D2.s_release(T) + D2.s_outside(T)
    return "\n".join(ln) + "\n"


def render(T: dict) -> dict:
    return {"KARTOCHKA_XL6K1.md": card(T), "ZAMOROZKA.md": zam_md(T), "ZAMOROZKA.json": zam_json(T)}
