"""Лист H5, круг 2: новые разделы документов пакета, только из csv (`h5_inputs`, `h5_b2cmp`, `h5_y2019`, `h5_dm`, `h5_release`, `h5_outside`, `h5_snap`). Формулировки выводятся кодом из чисел.

Карточка: раздел 9 «Что меняется при замене `UPR8.XG5.I5` на XL6·К1» (`s_replace`). `ZAMOROZKA.md`: разделы 10 «Что нужно в коде выпуска для id `LAD.*`» (`s_release`) и 11 «Входы вне git и восстановление» (`s_outside`).
"""
from __future__ import annotations

from models_v2.gl3v.xgbfix import h5_doc as D

SHORT = {"dev": "dev", "full": "full основное", "full_strict": "full строгое", "y2019": "2019", "y2022_2025": "2022–2025"}
LESTNICA = "docs/plany/lestnicy/XG5/LESTNICA.md"
RECOVER = "python3 -W ignore -m models_v2.gl3v.lest_xg5.run"


def pct(x, nd: int = 1) -> str:
    return D.fm(abs(float(x)), nd) + " %"


def target_line(fact, target, label: str = "факт 2019") -> str:
    """«факт 2019 выше / ниже цели на X %»: слово и число — из знака и величины 100·(факт / цель − 1); равенство — «равен цели»."""
    d = 100.0 * (float(fact) / float(target) - 1.0)
    if abs(d) < 5e-3:
        return f"{label} равен цели"
    return f"{label} {'выше' if d > 0 else 'ниже'} цели на {pct(d)}"


def conf_phrase(rows: list, ref: str = "I5K1") -> str:
    """Фраза о значимости различия по двустороннему p строк `h5_dm.csv` базы `ref`: «не подтверждено (p двуст. ≥ 0,05) в окнах …» / «подтверждено (p двуст. < 0,05) в окнах …»."""
    r = [x for x in rows if x["ref"] == ref and x["p_two"] != ""]
    no = [SHORT[x["window"]] for x in r if float(x["p_two"]) >= D.ALPHA]
    yes = [SHORT[x["window"]] for x in r if float(x["p_two"]) < D.ALPHA]
    parts = (["различие не подтверждено (p двуст. ≥ 0,05) в окнах: " + ", ".join(no)] if no else []) + (["различие подтверждено (p двуст. < 0,05) в окнах: " + ", ".join(yes)] if yes else [])
    return "; ".join(parts) if parts else "ряда нет"


def sets_of(rows: list, sid: str) -> list:
    """[(номер набора, входы, число обучений)] по строкам `h5_inputs.csv`; номер — как в таблице."""
    r = [x for x in rows if x["series"] == sid]
    nums = sorted({int(x["set_no"]) if x["set_no"] else 0 for x in r})
    return [(n, next(x["features"] for x in r if (int(x["set_no"]) if x["set_no"] else 0) == n), sum((int(x["set_no"]) if x["set_no"] else 0) == n for x in r)) for n in nums]


def s_inputs(T: dict) -> list:
    R = T["h5_inputs.csv"]
    xs, i5 = sets_of(R, "XL6K1"), sets_of(R, "I5K1")
    ln = ["**(а) Состав входов**", "",
          f"- XL6·К1: {len(xs)} набор(а) на {sum(c for *_, c in xs)} обучений (якорь × зерно): {'; '.join(f for _, f, _ in xs).replace('+', ', ')} — один перечень на все якоря и зёрна (`{kvsrc(R, 'XL6K1')}`).",
          f"- I5·К1: входы отбираются заново на каждом якоре и зерне (5 из 7 по `total_gain`); различных наборов — **{len(i5)}** на {sum(c for *_, c in i5)} обучений ({len({x['anchor'] for x in R if x['series'] == 'I5K1'})} якорей × {len({x['seed'] for x in R if x['series'] == 'I5K1'})} зерна; повторное обучение 2021 года в добавке совпало с dev)."
          if i5 and i5[0][1] != "не записано" else f"- I5·К1: наборы по якорям — «не записано» (`{kvsrc(R, 'I5K1')}`).", ""]
    ln += D.tab(["набор", "входы I5·К1", "обучений"], [[n, f.replace("+", ", "), c] for n, f, c in i5]) + [""]
    yrs = sorted({int(x["anchor"]) for x in R if x["series"] == "I5K1"})
    sds = sorted({int(x["seed"]) for x in R if x["series"] == "I5K1"})
    cell = lambda a, s: next((x["set_no"] for x in R if x["series"] == "I5K1" and int(x["anchor"]) == a and int(x["seed"]) == s), "—")  # noqa: E731
    return ln + ["Номер набора I5·К1 по якорям и зёрнам:", ""] + D.tab(["Якорь"] + [f"зерно {s}" for s in sds], [[a] + [cell(a, s) for s in sds] for a in yrs]) + [""]


def kvsrc(R: list, sid: str) -> str:
    return next(x["source"] for x in R if x["series"] == sid)


def s_accuracy(T: dict) -> list:
    rows = [r for r in T["h5_dm.csv"] if r["ref"] == "I5K1"]
    body = [[SHORT[r["window"]], D.sg(r["rel_pct"]), D.fm(r["p1"]), D.fm(r["p_rev"]), D.fm(r["p_two"])] for r in rows]
    return ["**(б) Точность: XL6·К1 против I5·К1** (разница М17, %; отрицательная — XL6·К1 численно лучше)", ""] + D.tab(["Окно", "разница, %", "p односторонний (XL6·К1 лучше)", "p обратной гипотезы", "p двусторонний"], body) \
        + ["", conf_phrase(T["h5_dm.csv"]) + ".", ""]


def b2_val(R: list, sid: str, key: str, kind: str = "item") -> float:
    return float(D.pick(R, kind=kind, series=sid, key=key)["value"])


def failed(R: list, sid: str, kind: str) -> list:
    """[(ключ, значение)] строк `kind` (year | ticker) ряда `sid`, не прошедших порог В2 (`ok` = 0)."""
    return [(x["key"], x["value"]) for x in R if x["kind"] == kind and x["series"] == sid and x["ok"] == "0"]


def fail_text(R: list, sid: str) -> str:
    ys, ts = failed(R, sid, "year"), failed(R, sid, "ticker")
    if not ys and not ts:
        return "все годы и все бумаги в пределах порога"
    return "вне порога: " + "; ".join(([f"годы {', '.join(f'{k} ({D.sg(v)} %)' for k, v in ys)}"] if ys else []) + ([f"бумаги {', '.join(f'{k} ({D.sg(v)} %)' for k, v in ts)}"] if ts else []))


def s_b2(T: dict) -> list:
    R = T["h5_b2cmp.csv"]
    g = lambda s, k: b2_val(R, s, k)  # noqa: E731
    rows = [["потеря dev к K2, %", D.sg(g("XL6K1", "loss_dev_pct")), D.sg(g("I5K1", "loss_dev_pct")), "—"], ["бумаг в пределах порога (из 17)", D.fm(g("XL6K1", "tickers_ok"), 0), D.fm(g("I5K1", "tickers_ok"), 0), "≥ 14"],
            ["лет в пределах порога (из 5)", D.fm(g("XL6K1", "years_ok"), 0), D.fm(g("I5K1", "years_ok"), 0), "≥ 4"], ["кризис 2020-02…04, %", D.sg(g("XL6K1", "crisis_pct")), D.sg(g("I5K1", "crisis_pct")), "≤ 1,0"],
            ["наибольшая потеря бумаги, %", D.sg(g("XL6K1", "max_ticker_pct")), D.sg(g("I5K1", "max_ticker_pct")), "порог 1,0"], ["наибольшая потеря года, %", D.sg(g("XL6K1", "max_year_pct")), D.sg(g("I5K1", "max_year_pct")), "порог 1,0"],
            ["М17 full", D.fm(g("XL6K1", "m17_full")), D.fm(g("I5K1", "m17_full")), "ворота"], ["В2 пройдена (1 — да)", D.fm(g("XL6K1", "b2_pass"), 0), D.fm(g("I5K1", "b2_pass"), 0), "—"]]
    return ["**(в) Критерий В2 рядом** (оба ряда — один код `lest_xg5.decide`, база `T2S5.K2`·К1, dev; `h5_b2cmp.csv`)", ""] + D.tab(["Показатель", "XL6·К1", "I5·К1", "порог В2"], rows) \
        + ["", f"- XL6·К1: {fail_text(R, 'XL6K1')}.", f"- I5·К1: {fail_text(R, 'I5K1')}.", ""]


def s_2019(T: dict) -> list:
    Y = T["h5_y2019.csv"]
    nm = {**D.NAMES, "HARJ_EXACT": "точная HAR-J (`T1c10.E1`·КЛ1)"}
    rows = [[nm[r["series"]], D.fm(r["m17_year"]), D.sg(r["vs_target_pct"], 1), D.sg(r["vs_harj_pct"], 3) if r["series"] != "HARJ_EXACT" else "—", D.fm(r["p_two_harj"]) if r["p_two_harj"] else "—"] for r in Y]
    tg = D.kv(T, "target_test2019")
    ln = ["**(г) 2019 год** (окно full, год даты прогноза 2019; цель теста 2019 — " + D.fm(tg, 3) + ")", ""] + D.tab(["Ряд", "М17 года", "к цели, %", "к точной HAR-J, %", "p двуст. (DM к точной HAR-J)"], rows) + [""]
    ln += [f"- {nm[r['series']]}: {target_line(r['m17_year'], tg)}" for r in Y if r["series"] in ("XL6K1", "I5K1")]
    x = D.pick(Y, series="XL6K1")
    ln += [f"- XL6·К1 к точной HAR-J на 2019: {D.sg(x['vs_harj_pct'], 3)} % (p двуст. {D.fm(x['p_two_harj'])}); у I5·К1: {D.sg(D.pick(Y, series='I5K1')['vs_harj_pct'], 3)} % (p двуст. {D.fm(D.pick(Y, series='I5K1')['p_two_harj'])}). Источник — {x['source']}.", ""]
    return ln


def s_choice(T: dict) -> list:
    return ["**(д) Как выбрана ступень**", "",
            f"Критерий В2: ворота (М17 full ≤ 0,97 × цель) и устойчивость на dev против K2; XL6·К1 выбрана по В2 при известном full у обеих версий: у I5 — выпуск R14, у XL6 — расчёт лестницы (full считается до выбора, ворота — на full); карточка лестницы — `{LESTNICA}`.", ""]


def s_replace(T: dict) -> list:
    return ["## 9. Что меняется при замене `UPR8.XG5.I5` на XL6·К1", "", "Числа — из csv этого каталога (`h5_inputs.csv`, `h5_dm.csv`, `h5_b2cmp.csv`, `h5_y2019.csv`); формулировки выводит код из чисел и знаков.", ""] \
        + s_inputs(T) + s_accuracy(T) + s_b2(T) + s_2019(T) + s_choice(T)


# ---- ZAMOROZKA.md ------------------------------------------------------------------------------------------------------------------------------------------------------------
def s_release(T: dict) -> list:
    R = T["h5_release.csv"]
    ln = ["## 10. Что нужно в коде выпуска для id `LAD.*`", "", "Перечень для дирижёра основной линии. Код выпуска (`models_v2/gl3v/common/fix_h*.py`) этим листом **не правится**; каждый пункт проверен по коду и читающей пробой при сборке "
          "(`h5_rel.probes`, без записи), результат записан в снимок `h5_snap.csv`; путь:строки — на момент сборки. `--check` код выпуска не вызывает; текущее состояние — `h5_main --gotovnost`.", ""]
    ln += D.tab(["№", "Пункт", "Где (путь:строки)", "Что вернул код выпуска", "Вывод", "Что нужно", "Чем проверить"], [[r["n"], r["item"], f"`{r['place']}`", r["observed"], r["verdict"], r["need"], r["check"]] for r in R]) + [""]
    return ln


def s_outside(T: dict) -> list:
    O, S_ = T["h5_outside.csv"], {r["key"]: r["value"] for r in T["h5_snap.csv"] if r["kind"] == "reestr_branch"}
    rows = [[r["group"], f"`{r['path']}`", r["in_git"], f"→ `{r['link_target']}`" if r["symlink"] == "да" else "нет", f"`{r['sha256'][:16]}…`" if r["sha256"] else "нет файла", r["copies"]] for r in O]
    ln = ["## 11. Входы вне git и восстановление", "", "Файлы, от которых зависит побитная сверка пакета. «В git» и «копии» — снимок на момент сборки (`h5_copies.csv`); ссылка и sha256 (полностью — `h5_outside.csv`) — с диска этой копии. "
          "Ссылки ведут через `~/Desktop/Старое/PhD_Vol_trading` (это ссылка на основную копию `~/Developer/PhD_Vol_trading`).", ""] + D.tab(["Группа", "Файл", "В git", "Ссылка", "sha256", "Копии"], rows) + [""]
    br = ", ".join(f"`{b}`: {n}" for b, n in sorted(S_.items())) or "нет"
    ln += [f"Строки реестра `LAD.XG5.*` (`docs/otchety/gl3v/REESTR.csv`) по локальным веткам на момент сборки: {br}; в остальных ветках, в том числе `gl3-v` и `main`, их нет (проверка `git grep -c LAD.XG5`). "
           "Позиции в `h5_reestr.csv` — позиции в ветке этой копии; при переносе строк в основную линию они изменятся, `--check` позиции живого реестра не читает.", "",
           "**Восстановление рядов.** Единственная команда проекта — расчётчик лестницы:", "", "```", f"OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 {RECOVER} --dev    # ряды dev XL6 (если файлов нет)",
           f"OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 {RECOVER} --full   # добавка 2022–2025", "```", "",
           "**Предупреждение:** `--dev` и `--full` пишут в `docs/otchety/gl3v/REESTR.csv` (строки `res`, один раз на пару; повторная запись отказывает) и перезаписывают `docs/plany/lestnicy/XG5/rezultat/ROWS.json`; "
           "`--register` пишет строки `reg` (дубль пары отказывает). Запускать только в копии, где это допустимо. Без записи в реестр ряды переобучает независимый скрипт проверки "
           "`docs/plany/xgb/proverki/scripts_h5/b_retrain.py` (ряды — только в scratch, сверка с сохранёнными; нужны `x0_order.parquet`, `features_all.parquet`). "
           "Ряды I5, K2, D1 пакет не обучает: они лежат в `data/regen/gl3v/UPR8`, `data/regen/gl3v/T2`, `data/regen/gl3v/U/T2S2` (D1 — ссылки на основную копию).", ""]
    return ln
