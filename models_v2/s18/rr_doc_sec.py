"""S-RR-DOC (`S_RR_SPEC.md` разд. 5.6, 9): разделы отчёта `S_RR_REPORT.md`. Ни одно число не вписано (№ 151): все — из таблиц `S_RR_*.csv`, ключей `S.RR.eval` / `S.RR.registered` и реестра `ALL_TRIALS.csv`.
Формулировки «лучше / не лучше / подтверждено» — кодом `ac_eval_tab.verdict` по Δ и p (№ 182 б). Тексты без чисел (просмотр, ограничения) — постоянные.
API: `tab`, `LBL`, `sec_dec`, `sec_qlike`, `sec_hyp`, `sec_years`, `sec_guard`, `sec_change`, `sec_power`, `sec_view`, `sec_limits`, `sec_not`, `sec_reg`, `PAIRS_Y`."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import ac_doc_sec as AS
from models_v2.s18 import rr_eval_chg as CH
from models_v2.s18 import rr_eval_cfg as C
from models_v2.s18 import rr_eval_tab as T

tab, num = AS.tab, C.num
LBL = {"S-RRK": "S-RRK (кандидат: цель обучения — диапазон баров)", "S-RRKl": "S-RRKl (контроль: медленная калибровка цели)", "S-RRKp": "S-RRKp (контроль: перестановка добавки внутри года)", "S-RRD": "S-RRD (форма C-D, цель — диапазон баров)",
       "S-RCK": "S-RCK (база: процедура R, форма C-K)", "S-RCD": "S-RCD (база: процедура R, форма C-D)", "X1": "X1", "W5-G": "W5-G", "K1": "HAR-J (K1)", "K2": "XGBoost (K2)", "K3": "LightGBM (K3)"}
PAIRS_Y = (("S-RRK", "S-RRKl"), ("S-RRK", "S-RCK"), ("S-RRD", "S-RCD"))
HEAD = ("строка", "ряд к базе", "Δ, % базы (минус — лучше)", "90 % интервал", "p DM NW-8", "p Холма (N)", "p SPA", "формулировка")


def _ci(lo, hi) -> str:
    return "[%s; %s]" % (num(lo, "%+.4f"), num(hi, "%+.4f"))


def sec_dec(d: dict) -> list:
    r = d["dec"].loc["RR-DEC"]
    return ["Код: **%s**. %s" % (r["value"], str(r["text"])[:1].upper() + str(r["text"])[1:]), "", "Ответ на вопрос Ж-273: **%s**." % d["dec"].loc["ответ Ж-273", "value"], "",
            "Строка H-RR4 (S-RRD к S-RCD) — отдельно, кодом RR-DEC не управляет: %s" % d["dec"].loc["H-RR4 (S-RRD к S-RCD)", "text"], ""]


def sec_qlike(d: dict) -> list:
    tb = d["tb"].set_index("series")
    rows = []
    for k in C.SHOWN:
        r = [LBL[k], num(tb.at[k, "qlike"], "%.6f")]
        for b in ("S-RCK", "S-RCD"):
            r += ["—", "—"] if k == b else [num(tb.at[k, "d_%s_pct" % b], "%+.4f"), _ci(tb.at[k, "lo90_%s" % b], tb.at[k, "hi90_%s" % b])]
        rows.append(r)
    n = int(tb.at["S-RRK", "n"])
    return ["QLIKE = среднее дневных потерь на %d общих датах D_M (%s…%s), без обрезки; оценка — по обычной RV. Δ(ряд к базе) в %% QLIKE базы, минус — ряд лучше; интервал — 90 %%, стационарный бутстрап." % (
        n, tb.at["S-RRK", "first_tplus"], tb.at["S-RRK", "last_tplus"]), ""] + tab(("ряд", "QLIKE", "Δ к S-RCK, %", "интервал", "Δ к S-RCD, %", "интервал"), rows)


def _row(r, lab: str) -> list:
    return [lab, "%s к %s" % (r["series"], r["base"]), num(r["delta_pct"], "%+.4f"), _ci(r["lo90"], r["hi90"]), num(r["p_dm"], "%.4g"), num(r["p_holm_N"], "%.4g"), num(r["p_spa_c"], "%.4g"), T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], r["base"])]


def sec_hyp(d: dict) -> list:
    st, tb, k = d["st"], d["tb"].set_index("series"), d["key"]
    rows = [_row(T._r(st, a, b), h) for h, (a, b) in T.HYP.items()]
    sep = T._r(st, "S-RRK", "S-RRKl")
    return ["Семейство Холма m = %d, N = %d (из ключа S.RR.registered; N_wide = %d). Подтверждение требует p Холма < 0,05 и p SPA своей строки < 0,05." % (k["m_family"], k["n_holm"], k["n_holm_wide"]), ""] + tab(HEAD, rows) + [
        "Раздельно: эффект медленной калибровки Δ(S-RRKl к S-RCK) = %s %%; эффект дневного снижения шума Δ(S-RRK к S-RRKl) = %s %% %s." % (num(tb.at["S-RRKl", "d_S-RCK_pct"], "%+.4f"), num(sep["delta_pct"], "%+.4f"), _ci(sep["lo90"], sep["hi90"])), ""]


def sec_years(d: dict) -> list:
    y, L = d["yrs"], []
    for a, b in PAIRS_Y:
        w = y[(y["series"] == a) & (y["base"] == b) & y["kind"].isin(("period", "half", "slice"))]
        rows = [(r["kind"], r["period"], int(r["n"]), num(r["delta_pct"], "%+.4f"), "—" if pd.isna(r["contrib_pct"]) else num(r["contrib_pct"], "%+.4f")) for _, r in w.iterrows()]
        L += ["%s к %s: Δ по периодам и срезам, %% QLIKE базы (вклады периодов в сумме дают Δ):" % (a, b), ""] + tab(("вид", "период / срез", "n", "Δ, %", "вклад, %"), rows)
    return L


def sec_guard(d: dict) -> list:
    g = d["gd"]
    rows = [(r["set"], r["id"], r["condition"], _v(r["value"]), "да" if r["passed"] else "нет") for _, r in g.iterrows()]
    return ["Защитные наборы А (к W5-G) и Б (к S-RCK) для S-RRK; печатаются при любом коде, входят в RR-DEC-3з / 2 / 1:", ""] + tab(("набор", "условие", "описание", "значение", "выполнено"), rows)


def _v(x) -> str:
    try:
        return num(float(x), "%+.4f")
    except ValueError:
        return str(x)


def sec_change(d: dict) -> list:
    c, rows = d["chg"], []
    for a, b in CH.PAIRS:
        g = c[c["pair"] == "%s|%s" % (a, b)].set_index("key")
        v = lambda k: g.at[k, "value"]  # noqa: E731
        rows.append(("%s к %s" % (a, b), num(v("p1"), "%.4f"), num(v("S"), "%.4f"), num(v("kappa"), "%.4f"), num(v("delta"), "%+.4f"), num(v("nz"), "%.4f"), num(v("share_lam_changed"), "%.4f"), g.at["formulation", "text"]))
    return ["Правило `AC_DIAG.md` без изменений: p1 — доля активных дат с |ln(F ряда / F базы)| > 1 %; S — валовое движение дневных потерь в % QLIKE базы; κ — индекс компенсации |Σd|/Σ|d|; Δ — разность QLIKE в % базы; "
            "Nz — эталон шума (цена разброса прогнозов при случайных изменениях такого размера, % QLIKE базы). Доля месяцев — с изменённым λ* среди активных.", ""] + tab(("пара", "p1", "S, %", "κ", "Δ, %", "Nz, %", "доля месяцев с изменённым λ*", "формулировка"), rows)


def sec_power(d: dict) -> list:
    p = d["pw"]
    rows = [(r["series"], r["base"], r["window"], int(r["n"]), num(r["effect_pct"], "%+.4f"), num(r["n_p08"], "%.0f")) for _, r in p.iterrows()]
    return ["Мощность (оценка, σ_LR по NW-8): n для мощности 0,8 при наблюдаемом эффекте; NaN — эффект не в пользу кандидата.", ""] + tab(("ряд", "база", "окно", "n", "эффект, % базы", "n для 0,8"), rows)


def sec_view(d: dict) -> list:
    return ["Просмотр до регистрации (нарушение запрета листа RR-CORE, раскрыто исполнителем): при проверке прохода разведочный скрипт напечатал λ* и блоки G (валидация по обычной RV) для нескольких месяцев рядов S-RRK и S-RRKp — первых активных и трёх поздних; "
            "в поздних месяцах λ* оказалась равной нулю, в ранних — положительной. Это одиночные месяцы, не вывод и не часть критерия. Спецификация, правило и критерии зафиксированы раньше просмотра и после него не менялись; просмотр записан дирижёром в журнал как просмотр.", ""]


def sec_limits(d: dict) -> list:
    return ["Роль «мера по диапазону — цель обучения» испытана вне гибрида в Д17 F (вариант tgt_pk) и проиграла во всех шести основах; здесь нейтрализованы названные причины (уровень — однородностью R и калибровкой ĉ, межбарные гэпы — мерой RR, окно — как у RV цели, валидация — по RV).",
            "Предусловие П1 проверено только на барах до конца 2017 года (спокойные годы); на D_M отношение RR/RV может вести себя иначе. Доля шума ν — оценка; сравнение мер несмещено, уровень — нет.",
            "Слои X1 и W5 считаются над реальной RV и не меняются: эффект может быть перевзвешен доверием. Условное смещение цели диапазона (скачок внутри бара) не исключено.",
            "Механизм выбран после AC и всех пилотов S; результат на той же D_M изученной истории — исследовательский, не независимое подтверждение.", ""]


def sec_not(d: dict) -> list:
    return ["Не утверждается: перенос на новый период; замена базового ряда (решает владелец, класс A); восстановление параметров; разработка гибрида ни одним кодом не закрывается (Ж-273).", ""]


def sec_reg(d: dict) -> list:
    k, t = d["reg"], d["tr"]
    rows = [(r["id"], r["status"], r["registered_at"]) for _, r in t.iterrows()]
    return tab(("id", "статус", "registered_at"), rows) + ["Ключ `S.RR.registered`: rows = %d, registered_at %s, N = %d (до регистрации %d), N_wide = %d (до %d)." % (k["rows"], k["registered_at"], k["n"], k["n_base"], k["n_wide"], k["n_wide_base"])]
