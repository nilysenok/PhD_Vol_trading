"""Сборка `PRICHINY.md` из таблиц генератора (числа — только из таблиц; ключевые утверждения проверяются, иначе отказ)."""
from __future__ import annotations

import pandas as pd

MODELS = ("GRU", "LSTM", "LGB", "HARJ", "XGB")
NAMES = {"GRU": "GRU", "LSTM": "LSTM", "LGB": "LightGBM (T3c3.F3)", "HARJ": "HAR-J FINAL", "XGB": "XGBoost (T2U.Kv)"}


class ClaimFailed(Exception):
    """Утверждение текста не следует из таблиц."""


def f(x, n=3) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def pc(x, n=1) -> str:
    return f(x, n) + " %"


def one(df: pd.DataFrame, col: str, **kw) -> float:
    s = df
    for k, v in kw.items():
        s = s[s[k] == v]
    if len(s) != 1:
        raise ClaimFailed(f"{kw}: строк {len(s)}")
    return float(s[col].iloc[0])


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise ClaimFailed(msg)


def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = ["| " + " | ".join(fmt.get(c, lambda v: f(v) if isinstance(v, float) else str(v))(r[c]) for c in df.columns) + " |" for _, r in df.astype(object).iterrows()]
    return head + "\n".join(rows) + "\n"


def _wide(df: pd.DataFrame, idx: str, val: str, n=3) -> str:
    p = df.pivot(index=idx, columns="model", values=val)[list(MODELS)].reset_index()
    if idx == "reg":
        p["reg"] = p["reg"].map({0: "низкая σ", 1: "средняя σ", 2: "высокая σ"})
    return table(p, {c: (lambda v: f(v, n)) for c in MODELS} | {idx: str})


def bv_ok(T: dict) -> bool:
    b = lambda m, c: one(T["behav"], c, model=m, window="full")  # noqa: E731
    return b("GRU", "acf22_lnF") > b("LGB", "acf22_lnF") and b("GRU", "resp_F_k0") < b("HARJ", "resp_F_k0")


def decomp_md(T: dict) -> str:
    out = ""
    for w, title in (("dev", "dev (строго t⁺ ≤ 31.12.2021), для выбора"), ("full", "full 2017–2025, справочно, «просмотр»")):
        d = T["decomp"][T["decomp"]["window"] == w]
        rows = [{"ряд": NAMES[m] + (" + КЛ1" if v == "KL1" else ""), **{k: float(r[k]) for k in ("q", "level", "slope", "resid", "bias")}}
                for m in MODELS for v in ("raw", "KL1") for r in [d[(d.model == m) & (d.variant == v)].iloc[0]]]
        out += f"**{title}** — М17-свёртка (среднее по 17 бумагам); q = уровень + наклон + остаток; bias = mean ln(RV/F).\n\n" + table(pd.DataFrame(rows).rename(columns={
            "q": "QLIKE", "level": "уровень", "slope": "наклон", "resid": "остаток"})) + "\n"
    return out


def render(T: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта
    cal, ex, dc = T["calib"], T["excl"], T["decomp"]
    k = lambda m, w: one(cal, "m17_kl1", model=m, window=w)  # noqa: E731
    r = lambda m, w: one(cal, "m17_raw", model=m, window=w)  # noqa: E731
    e = lambda m, v, s: one(ex, s, model=m, variant=v)  # noqa: E731
    need(k("HARJ", "full") < k("GRU", "full") < min(k(m, "full") for m in ("LGB", "XGB", "LSTM")), "порядок КЛ1 full: HAR-J < GRU < остальные")
    need(all(e("GRU", "KL1", "full_no2022") > e(m, "KL1", "full_no2022") for m in ("HARJ", "XGB")) and e("GRU", "KL1", "only2022") < min(e(m, "KL1", "only2022") for m in ("HARJ", "LGB", "XGB", "LSTM")), "вне 2022 GRU хуже HAR-J и XGB; в 2022 лучше всех")
    need(T["pit"]["max_abs_diff"][T["pit"]["mode"] == "честный"].max() == 0.0 and (T["pit"]["max_abs_diff"][T["pit"]["mode"] != "честный"] > 0).all(), "PIT: честный 0, мутант > 0")
    need(T["repro"]["abs_diff"].max() < 1e-9, "воспроизведение KAL_OSN")
    d = lambda m, v, w, c: one(dc, c, model=m, variant=v, window=w)  # noqa: E731
    yq = lambda m, y: one(T["years"], "q", model=m, variant="KL1", year=y)  # noqa: E731
    reg = lambda m: one(T["regimes"], "q", model=m, variant="KL1", window="full", reg=2)  # noqa: E731
    need(sorted(MODELS, key=lambda m: k(m, "dev")).index("GRU") == 3, "dev КЛ1: GRU четвёртая из пяти")
    need(all(d("GRU", "KL1", "dev", c) > d("HARJ", "KL1", "dev", c) for c in ("level", "slope", "resid")), "dev КЛ1: GRU хуже HAR-J по уровню, наклону и остатку")
    need(d("LGB", "raw", "dev", "resid") < d("GRU", "raw", "dev", "resid") and yq("GRU", 2020) > yq("HARJ", 2020), "dev: остаток LightGBM < GRU; 2020: GRU хуже HAR-J")
    need(reg("GRU") < min(reg(m) for m in ("HARJ", "LGB", "XGB", "LSTM")), "режим высокой σ (full): GRU лучше остальных")
    need(max(abs(d(m, "raw", w, "bias")) for m in ("GRU", "LSTM") for w in ("dev", "full")) < 0.05, "сырой bias GRU, LSTM ≈ 0")
    sm = lambda m: one(T["behav"], "sd_dlnF", model=m, window="full")  # noqa: E731
    need(max(sm(m) for m in ("GRU", "LSTM", "XGB")) < min(sm("LGB"), sm("HARJ")) and bv_ok(T), "гладкость: GRU, LSTM, XGBoost < LightGBM, HAR-J; память GRU > LightGBM; реакция GRU < HAR-J")
    gap = r("LGB", "full") - k("GRU", "full")
    yb = T["years"][(T["years"]["model"] == "GRU") & (T["years"]["variant"] == "raw")]["bias"]
    bh = T["behav"]
    bv = lambda m, c: one(bh, c, model=m, window="full")  # noqa: E731
    cal_part = r("LGB", "full") - k("LGB", "full")
    pit = T["pit"]
    ls = T["leak_sens"]
    tl = T["tail2022"]
    s = f"""# PRICHINY — почему GRU сильна на h22 (лист Р5-GRU, Ж-315, 28.11.2026)

Генератор: `python3 -m models_v2.gl3v.gru22.run --write | --check`. Только чтение сохранённых рядов; архивные модели не менялись. Окна: dev — строго t⁺ ≤ 31.12.2021 (выбор); full — годы даты 2017–2025, справочно, **«просмотр»** ((60), (71)). Единицы — QLIKE и проценты. Таблицы — `GRU22_*.csv` рядом.
Ряды: GRU, LSTM — `M7-*-full_h22` (КЛ1 из `KAL`); LightGBM — `T3c3.F3`; HAR-J — `T1-FULL-FINAL`; XGBoost — `T2U.Kv`. КЛ1 для не-GRU/LSTM посчитан **диагностически, вне правила (24)**, кандидатом не является.

## 1. Главный вывод
**0,774 — это не сила сети, а (а) поправка уровня КЛ1 над рядом с нулевым ln-смещением (оценка E ln RV), и (б) один эпизод 2022 года. Утечки нет.**
- Калибровка КЛ1 даёт GRU {pc(one(cal, "gain_pct", model="GRU", window="full"))} на full ({f(r("GRU", "full"), 4)} → {f(k("GRU", "full"), 4)}) и {pc(one(cal, "gain_pct", model="GRU", window="dev"))} на dev. Сырой ряд GRU слабее сырого HAR-J: full {f(r("GRU", "full"))} против {f(r("HARJ", "full"))}, dev {f(r("GRU", "dev"))} против {f(r("HARJ", "dev"))}.
- При **одинаковой** КЛ1 GRU уступает HAR-J: full — HAR-J {f(k("HARJ", "full"), 4)} < GRU {f(k("GRU", "full"), 4)} < LSTM {f(k("LSTM", "full"))} < LightGBM {f(k("LGB", "full"))} < XGBoost {f(k("XGB", "full"))}; dev — HAR-J {f(k("HARJ", "dev"))}, LightGBM {f(k("LGB", "dev"))}, XGBoost {f(k("XGB", "dev"))}, GRU {f(k("GRU", "dev"))}, LSTM {f(k("LSTM", "dev"))} (GRU — четвёртая из пяти).
- Разрыв GRU с LightGBM {f(gap)} ({f(r("LGB", "full"))} → {f(k("GRU", "full"))}) = {f(cal_part)} (КЛ1 на LightGBM, диагностика) + {f(gap - cal_part)} (остаток). Остаток целиком из 2022: без 2022 GRU+КЛ1 {f(e("GRU", "KL1", "full_no2022"))} против LightGBM+КЛ1 {f(e("LGB", "KL1", "full_no2022"))} и HAR-J+КЛ1 {f(e("HARJ", "KL1", "full_no2022"))}; только 2022 — GRU {f(e("GRU", "KL1", "only2022"))}, HAR-J {f(e("HARJ", "KL1", "only2022"))}, LightGBM {f(e("LGB", "KL1", "only2022"))}.
- PIT калибровки (раздел 6): множитель КЛ1 дня d по данным, усечённым до t⁺ ≤ d, совпадает с множителем полного кадра **ровно** (расхождение {f(pit['max_abs_diff'][pit['mode'] == 'честный'].max(), 1)}); даже пул на 31 день вперёд (мутант) изменил бы М17 GRU full лишь на {f(one(ls, 'diff', model='GRU', window='full'), 4)} (минус — «улучшил бы»). Утечки в калибровке нет, и она не объяснила бы разрыв.

## 2. Разложение потерь (h22, 5 рядов)
Разложение точное внутри бумаги: уровень = mean(r) − 1 − ln mean(r), r = RV/F (ошибка среднего уровня прогноза); наклон — часть, снимаемая линейным пересчётом ln F → a + b·ln F; остаток — шум ln RV при этом пересчёте. a, b подогнаны на самой группе — **потолок**, не прогноз.

{decomp_md(T)}Годы (full, просмотр; КЛ1) — QLIKE по году даты:

{_wide(T["years"][T["years"]["variant"] == "KL1"], "year", "q")}
Без кризисов (М17, КЛ1): таблица `GRU22_EXCL.csv`:

{table(ex[ex["variant"] == "KL1"].assign(model=lambda d: d["model"].map(NAMES)).drop(columns="variant"))}
2022 по кварталам (сырые ряды, QLIKE):

{_wide(T["quarters"][T["quarters"]["variant"] == "raw"], "qtr", "q")}
Режимы σ (терциль ln rv_m0 по строго прошлым датам бумаги, ≥ 250 дат истории; КЛ1; QLIKE): dev —

{_wide(T["regimes"][(T["regimes"]["variant"] == "KL1") & (T["regimes"]["window"] == "dev")], "reg", "q")}
full (просмотр) —

{_wide(T["regimes"][(T["regimes"]["variant"] == "KL1") & (T["regimes"]["window"] == "full")], "reg", "q")}
Бумаги — `GRU22_TICKERS.csv`, `GRU22_TICK2022.csv`: в 2022 году GRU лучше HAR-J (КЛ1) у {int((T["tick2022"].pipe(lambda t: t[(t.part == "2022") & (t.variant == "KL1")].pivot(index="ticker", columns="model", values="q")).pipe(lambda p: p.GRU < p.HARJ)).sum())} бумаг из 17, вне 2022 — у {int((T["tick2022"].pipe(lambda t: t[(t.part == "not2022") & (t.variant == "KL1")].pivot(index="ticker", columns="model", values="q")).pipe(lambda p: p.GRU < p.HARJ)).sum())}.

## 3. Вклад калибровки и вклад сети
{table(cal.assign(model=cal["model"].map(NAMES)).rename(columns={"m17_raw": "М17 без КЛ", "m17_kl1": "М17 с КЛ1", "gain_pct": "выигрыш, %", "c_mean": "ср. множитель c"}), {"выигрыш, %": lambda v: f(v, 1)})}
- КЛ1 = exp(var(ln(RV/F))/2) по закрытым парам пула: поправка Йенсена. У GRU и LSTM сырой bias ≈ 0 (ряд — оценка E ln RV), поэтому множитель попадает ровно в нужный сдвиг уровня и снимает {f(one(dc, "level", model="GRU", variant="raw", window="dev"), 3)} → {f(one(dc, "level", model="GRU", variant="KL1", window="dev"), 3)} уровня на dev.
- «Вклад сети» после КЛ1 (dev, GRU − HAR-J): уровень {f(one(dc, "level", model="GRU", variant="KL1", window="dev") - one(dc, "level", model="HARJ", variant="KL1", window="dev"))}, наклон {f(one(dc, "slope", model="GRU", variant="KL1", window="dev") - one(dc, "slope", model="HARJ", variant="KL1", window="dev"))}, остаток {f(one(dc, "resid", model="GRU", variant="KL1", window="dev") - one(dc, "resid", model="HARJ", variant="KL1", window="dev"))}: сеть хуже по всем трём.

## 4. Что GRU делает иначе (сырой ряд, `GRU22_BEHAV.csv`; ср. по бумагам)
{table(T["behav"][["model", "window", "sd_lnF", "sd_dlnF", "acf1_lnF", "acf22_lnF", "acf22_err", "bias_blk_sd", "corr_pitbias_err", "resp_F_k0", "resp_F_k5", "resp_y_k0", "resp_y_k5"]].assign(model=lambda d: d["model"].map(NAMES)))}
sd_dlnF — шаг прогноза день к дню (гладкость); acf22_lnF — память прогноза; acf22_err — персистентность ошибки ln(RV/F); bias_blk_sd — разброс смещения по блокам 126 сессий; corr_pitbias_err — корреляция PIT-смещения (252 закрытые пары) с ошибкой строки; resp_F_k — реакция ln F через k сессий после скачка (RV_d > 2·RV за 22 дня), resp_y — то же для ln факта.
- GRU, LSTM и XGBoost — самые гладкие (GRU {f(one(T["behav"], "sd_dlnF", model="GRU", window="full"), 3)}, XGBoost {f(one(T["behav"], "sd_dlnF", model="XGB", window="full"), 3)} против {f(one(T["behav"], "sd_dlnF", model="LGB", window="full"), 3)} у LightGBM и {f(one(T["behav"], "sd_dlnF", model="HARJ", window="full"), 3)} у HAR-J), память прогноза выше (acf22 {f(one(T["behav"], "acf22_lnF", model="GRU", window="full"), 2)} против {f(one(T["behav"], "acf22_lnF", model="LGB", window="full"), 2)}); реакция на скачок слабая ({f(one(T["behav"], "resp_F_k0", model="GRU", window="full"), 3)} против {f(one(T["behav"], "resp_F_k0", model="HARJ", window="full"), 3)} у HAR-J при факте {f(one(T["behav"], "resp_y_k0", model="GRU", window="full"), 3)}).
- Но на dev гладкость и память не дают лучшей динамики: остаток GRU {f(one(dc, "resid", model="GRU", variant="raw", window="dev"))} против {f(one(dc, "resid", model="LGB", variant="raw", window="dev"))} у LightGBM и {f(one(dc, "resid", model="HARJ", variant="raw", window="dev"))} у HAR-J.
- 2022: потери сосредоточены в немногих строках — на 200 худших строках года {f(one(tl, "top200_loss_share", model="GRU"), 2)} потери GRU и {f(one(tl, "top200_loss_share", model="HARJ"), 2)} потери HAR-J; средняя ошибка e там {f(one(tl, "top200_mean_e", model="GRU"), 2)} (GRU), {f(one(tl, "top200_mean_e", model="HARJ"), 2)} (HAR-J), {f(one(tl, "top200_mean_e", model="LGB"), 2)} (LightGBM), {f(one(tl, "top200_mean_e", model="XGB"), 2)} (XGBoost). До шока (даты 03.01–18.02.2022) ln F GRU выше HAR-J на {f(one(tl, "pre_shock_lnF", model="GRU") - one(tl, "pre_shock_lnF", model="HARJ"), 2)}, выше LightGBM на {f(one(tl, "pre_shock_lnF", model="GRU") - one(tl, "pre_shock_lnF", model="LGB"), 2)}. Выигрыш 2022 — более высокий и персистентный уровень F перед непредсказуемым шоком; в 2020 (год-шок) GRU, наоборот, хуже HAR-J ({f(one(T["years"], "q", model="GRU", variant="KL1", year=2020), 3)} против {f(one(T["years"], "q", model="HARJ", variant="KL1", year=2020), 3)}). Один эпизод — не статистика.

## 5. Корень: ошибка уровня и динамики по годам
Смещение mean ln(RV/F) по годам (сырые ряды) — `GRU22_YEARS.csv`; у GRU оно меняет знак от года к году ({f(yb.min(), 2)}…{f(yb.max(), 2)}), то есть уровень GRU не стабилен — блоковый разброс смещения {f(one(T["behav"], "bias_blk_sd", model="GRU", window="full"), 2)} против {f(one(T["behav"], "bias_blk_sd", model="HARJ", window="full"), 2)} у HAR-J.

## 6. Проверка PIT калибровки КЛ1 (главный вопрос листа)
{table(pit.assign(model=pit["model"].map(NAMES)), {"max_abs_diff": lambda v: f(v, 6)})}
Метод: для каждой 25-й даты d (ряд 2017–2025, все 17 бумаг) множитель на кадре, усечённом до пар t⁺ ≤ d (плюс строки самой даты как запрос), сравнён с множителем полного кадра; «мутант +31 д» — запросная дата сдвинута на 31 календарный день вперёд (≈ 22 сессии, пул видит будущее). Честный расчёт — ровно 0, мутант ловится. Воспроизведение `KAL_OSN.csv` (М17 сырых рядов и КЛ1 GRU/LSTM, dev и full): максимум расхождения {T["repro"]["abs_diff"].max():.1e} — `GRU22_REPRO.csv`.
Чувствительность к утечке (КЛ1, пул +31 д; `GRU22_LEAK.csv`): М17 GRU dev {f(one(ls, "m17_kl1_pit", model="GRU", window="dev"), 4)} → {f(one(ls, "m17_kl1_pool_plus31d", model="GRU", window="dev"), 4)}, full {f(one(ls, "m17_kl1_pit", model="GRU", window="full"), 4)} → {f(one(ls, "m17_kl1_pool_plus31d", model="GRU", window="full"), 4)}: утечка такого размера дала бы {pc(100 * abs(one(ls, "diff", model="GRU", window="full")) / one(ls, "m17_kl1_pit", model="GRU", window="full"))}, а выигрыш КЛ1 — {pc(one(cal, "gain_pct", model="GRU", window="full"))}.
**Не проверяется по рядам**: PIT самой сети (обучение по t⁺ ≤ 31.12.(Y−2), валидация Y−1) — по карточке `NN3_CARD.md`/`M7_CARD.md` и `VERIFY_M7.md` («нет утечки»); пересчёта сети здесь нет.

## 7. Переносимые механизмы (гипотезы, счёта новых моделей нет)
1. **Поправка уровня отдельным слоем над любой моделью.** КЛ1 на HAR-J h22: dev {f(r("HARJ", "dev"))} → {f(k("HARJ", "dev"))}, full {f(r("HARJ", "full"))} → {f(k("HARJ", "full"))}; на LightGBM F3: dev {f(r("LGB", "dev"))} → {f(k("LGB", "dev"))}, full {f(r("LGB", "full"))} → {f(k("LGB", "full"))}. Основа главного вывода: «цель 0,774» достижима поправкой, не сетью; решение по HAR-J и LightGBM — Р5-HJ22, Р5-LGB по правилу (24), не задним числом.
2. **Обучение в ln-масштабе + арифметическая поправка** (у GRU bias ≈ 0, уровень снимается одним множителем). Проверить, в каком масштабе обучены LightGBM F3 и XGBoost (bias сырого ряда на dev: LightGBM {f(d("LGB", "raw", "dev", "bias"), 2)}, XGBoost {f(d("XGB", "raw", "dev", "bias"), 2)}, GRU {f(d("GRU", "raw", "dev", "bias"), 2)} — у деревьев F уже выше геометрической середины, КЛ1 даёт им меньше).
3. **Сглаженный прогноз с долгой памятью** (acf22 {f(bv("GRU", "acf22_lnF"), 2)}, шаг {f(bv("GRU", "sd_dlnF"), 2)}) страхует от недопрогноза в шок: единственное его преимущество — 2022. На dev, где шоков такого размера нет, у LightGBM остаток меньше. Перенос (признаки долгой памяти RV 66/126 сессий, максимум за окно; сглаживание зёрен/окон) — гипотеза для h22 LightGBM и гибрида; проверять только на dev по годам, 2022 не использовать для выбора ((70)).
4. **Асимметрия QLIKE (запас по уровню)**: потери 2022 — на 200 строках из {int(one(tl, "n_rows_2022", model="GRU"))}. Гипотеза: режимно-зависимый множитель или пол уровня, зависящий от прошлого максимума RV (PIT); в режиме высокой σ GRU+КЛ1 лучше остальных (full), в низкой и средней — хуже.
5. **Не переносить**: «рекуррентная сеть сильнее» — не подтверждается вне 2022 (GRU+КЛ1 четвёртая из пяти на dev и вне 2022 по HAR-J и XGBoost).

## 8. Честная половина
- full — просмотр; выбор по dev; разложение с подгоном a, b — потолок.
- КЛ1 для LightGBM, HAR-J, XGBoost — диагностика вне правила (24); итог о них не заявляется.
- Единственный эпизод 2022 — не статистика; 2020 — противоположный знак.
- Закрыто: пересчёт М17 всех ячеек совпал с `KAL_OSN` (1e-9); PIT КЛ1 — точное совпадение; мутанты — в `tests/test_gl3v_gru22_*.py`.
"""
    return s
