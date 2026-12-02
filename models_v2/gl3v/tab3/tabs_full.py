"""Таблицы 3.2, 3.6–3.9 (М17 full 2017–2025): оригинал / воспроизведённый / исправленный (точная версия или свои ключи) / итоговый (рекомендованная, общие ключи)."""
from __future__ import annotations

from . import snap as S, spec
from .readers import Inputs, num
from .tabs import mk

FULL = "М17 full, даты прогноза 2017–2025, общие ключи семи рядов"
HLAB = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибрид": "Гибридная", spec.HJX: spec.HJX, spec.HJS: spec.HJS}


def _exact(snap: dict, model: str, h: int):
    return S.exact(snap, model, h)  # роли — по (59): точная = наиболее точная по dev


def t32(inp: Inputs, res, snap) -> list:
    out = []
    for y in [*spec.YEARS, "2026*", "Среднее 2017-2025"]:
        for h in spec.HS:
            r = res[h]
            col, row = f"QLIKE H = {h}", str(y)
            o, (rep, st, src) = inp.o("3.2", row, col), inp.r("3.2", row, f"H={h}")
            if isinstance(y, int):
                fin, fix = float(r["by_year"]["HAR-J"].loc[y]), float(r["own_by_year"]["HAR-J"].loc[y])
                n = int((r["keys"]["year"] == y).sum())
                expl = ("на общих ключах семи рядов в этом году меньше 17 бумаг (у GJR-GARCH M7 нет MTLR в 2017): М17 года не определён (отказ общего модуля); "
                        "годовая оценка — на своих ключах HAR-J (столбец «исправленный»)" if fin != fin else f"вклад года в среднее девяти лет: {fin / len(spec.YEARS):.4f}".replace(".", ","))
            elif y == "2026*":
                fix = fin = None
                n, expl = "", "не считается: окно М17 full — даты прогноза ≤ 2025-12-31 (60); показан только оригинал и его воспроизведение"
            else:
                fin, fix, n, expl = r["rows"]["HAR-J"]["qlike_d1"], r["own_m17"]["HAR-J"], len(r["keys"]), "итог — D1 (среднее девяти годовых) на общих ключах; исправленный — М17 full версии на своих ключах"
            out.append(mk("3.2", row, col, o, rep, fix, fin, st, f"{src}; HAR-J {r['meta']['HAR-J']['series_id']} ({r['meta']['HAR-J']['kl']})", FULL, n, expl))
    return out


def t32x(inp: Inputs, res, snap) -> list:
    """R14 (Ж-332): сильнейшая (точная) HAR-J по годам и М17 full — для рисунков 3.7–3.9, где гибрид стоит рядом с HAR-J (файл `TAB_ITOG_3.2_HJX.csv`; таблица 3.2 диссертации — простая версия)."""
    out = []
    for y in [*spec.YEARS, "М17 full"]:
        for h in spec.HS:
            hx = res[h]["hjx"]
            col = f"QLIKE H = {h}"
            if y == "М17 full":
                fin, fix, n, expl = hx["row"]["qlike_m17"], None, len(res[h]["keys"]), "М17 full точной HAR-J на общих ключах семи рядов (то же число, что строка «QLIKE HAR-J (точная)» таблицы 3.8)"
            else:
                fin, fix = float(hx["by_year"].loc[y]), float(hx["own_by_year"].loc[y])
                n = int((res[h]["keys"]["year"] == y).sum())
                expl = "на общих ключах в этом году меньше 17 бумаг: годовая оценка — на своих ключах (столбец «исправленный»)" if fin != fin else ""
            out.append(mk("3.2", str(y), col, None, None, fix, fin, "посчитано", f"FIX_h{h} (снимок); {hx['meta']['label']}", FULL, n, expl))
    return out


def _gap(x, goal) -> str:
    return f"{100 * (x / goal - 1):+.1f} %".replace(".", ",")


def t36(inp: Inputs, res, snap) -> list:
    out = []
    for m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
        for h in spec.HS:
            r, meta = res[h], res[h]["meta"][m]
            lab, col = HLAB[m], f"H = {h}"
            rep, st, src = inp.r("3.7", lab, col)
            ex = _exact(snap, m, h) if m != "Гибрид" else None
            fin = r["rows"][m]["qlike_m17"] if m in r["rows"] else None
            goal = spec.TARGETS[(m, h)]
            state = ("цель достигнута" if fin <= goal else "цель не достигнута") + f" ({_gap(fin, goal)}; цель {str(goal).replace('.', ',')})"
            if m == "Гибрид":  # R8: канал — принятая ступень, статус по числу блока `hybrid`; слова ступени — справочно
                state += f"; {meta['label']}"
            expl = state + (f"; исходное {inp.o('3.7', lab, col)} не воспроизводится (воспроизведение {float(rep):.3f}), причина не установлена" if (m, h) == ("LightGBM", 5) else "")
            if m == "HAR-J" and r["hjx"]["meta"]["series_id"] != meta["series_id"]:  # (142) Ж-332: рядом с гибридом основная строка HAR-J — точная; рекомендованная — отдельной строкой со статусом цели
                hx = r["hjx"]
                out.append(mk("3.6", m, col, inp.o("3.7", lab, col), rep, ex["m17_full_cal"] if ex else None, hx["row"]["qlike_m17"], st, f"{src}; FIX_h{h} (снимок)",
                              f"{FULL}; исправленный — точная версия на своих ключах (FIX)", len(r["keys"]),
                              f"основная строка HAR-J — точная (сильнейшая) версия {hx['meta']['label']} ((142)); статус цели HAR-J — по рекомендованной версии, в строке «HAR-J (простая)»"))
                out.append(mk("3.6", "HAR-J (простая)", col, None, None, None, fin, "посчитано", f"FIX_h{h} (снимок)", FULL, len(r["keys"]),
                              f"{state}; простая (рекомендованная) версия {meta['label']}; исходного числа диссертации у неё нет (число диссертации — у строки «HAR-J»)"))
                continue
            out.append(mk("3.6", m, col, inp.o("3.7", lab, col), rep, ex["m17_full_cal"] if ex else None, fin, st, f"{src}; FIX_h{h} (снимок)",
                          f"{FULL}; исправленный — точная версия на своих ключах (FIX)", len(r["keys"]), expl))
    for m in ("GJR-GARCH", "LSTM", "GRU"):
        for h in spec.HS:
            out.append(mk("3.6", m, f"H = {h}", None, None, None, res[h]["rows"][m]["qlike_m17"], "посчитано", res[h]["meta"][m]["series_id"], FULL, len(res[h]["keys"]),
                          "расширение таблицы до семи моделей; исходного числа нет"))
    return out


def t37(inp: Inputs, res, snap) -> list:
    out = []
    for h in spec.HS:
        a1 = next((x for x in inp.dm_old if int(x["h"]) == h and "hybrid_adaptive" in x["label"]), None)
        o_t, o_p = inp.o("3.8", str(h), "t-стат."), inp.o("3.8", str(h), "p-value")
        out.append(mk("3.7", f"h={h}", f"t (оригинал, p = {o_p} → простое t по пулу строк)", o_t, a1["t_simple_pool"] if a1 else None, None, None, "не воспроизводится (h5)" if h == 5 else "воспроизведено",
                      "audit/A1_dm_recompute.csv; STAT/DM_STARY.md", "старая процедура: простое t по пулу строк, без учёта зависимости (52)", a1["n"] if a1 else "",
                      "t = 3,41 из сохранённых рядов не получается (0,16); не утверждаем, что число вписано вручную"))
    out += dm_final(inp)
    return out


def _fm(v: str) -> str:
    return "не определён" if v == "" else f"{float(v):.4g}".replace(".", ",")


def dm_final(inp: Inputs) -> list:
    """Строки DM из итоговой статистики (STAT/FINAL_ZH1.csv, FINAL_ZH2.csv; окно full). Гибрид — канал блока `hybrid` манифеста FIX (R8: HH½, P5½, M22; подпись ряда — в столбце «гибрид» итоговой статистики); строка резерва (47) — «недостаточно данных» (66)."""
    out = []
    for x in sorted((x for x in inp.final if x["window"] == "full"), key=lambda x: (int(x["h"]), x["family"] != "main", x["hyp"])):
        res = x["reserve"] == "да"
        name = x["hybrid"].split(" (")[0]
        status = f"{name}, гипотеза: {x['status']}" if res else x["status"]
        fam = "основное семейство, Холм m = 9" if x["family"] == "main" else "расширенное семейство, Холм m = 9 (отдельный)"
        ex = [f"гибрид: {x['hybrid']}", f"база: {x['base']}", f"М17 гибрида {_fm(x['m17_new'])}, базы {_fm(x['m17_base'])}, Δ {_fm(x['delta_pct'])} %", f"T = {x['T']} дат"]
        ex += [f"статус до решения о резерве: {x['status_raw']}"] * (x["status_raw"] != x["status"]) + [x["note"]] * bool(x["note"])
        out.append(mk("3.7", f"h={x['h']}: {x['base'].split(':')[0]}", "DM (HLN, Ньюи–Уэст) / p1 / p Холма / p бутстрапа", None, None, None,
                      f"{_fm(x['dm_hln'])} / {_fm(x['p1'])} / {_fm(x['p_holm'])} / {_fm(x['p_boot'])}", status, f"STAT/FINAL_ZH{1 if x['family'] == 'main' else 2}.csv ({x['hyp']})",
                      f"DM на D_t (45), {fam}, α = 5 %", x["n_rows"], "; ".join(ex)))
    return out


def t38(inp: Inputs, res, snap) -> list:
    out = []
    mets = (("QLIKE", "qlike_m17", "QLIKE (М17)", 4), ("RMSE (×10⁴)", "rmse_e4", "rmse_e4", 3), ("MAE (×10⁴)", "mae_e4", "mae_e4", 3))
    for lab, key, _, _ in mets:
        for m, a1m in (("HAR-J", "HAR-J"), (spec.HJS, None), ("Гибрид", "Гибрид")):
            for h in spec.HS:
                row, col = f"{lab} {HLAB[m]}", f"h = {h} день"
                differs = res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"]
                if m == spec.HJS:  # (142) Ж-332: рекомендованная (простая) HAR-J — отдельной строкой, если отличается от точной; исходного числа и воспроизведения у неё нет
                    if differs:
                        out.append(mk("3.8", row, col, None, None, None, res[h]["rows"]["HAR-J"][key], "посчитано", f"FIX_h{h} (снимок); MET_SPEC.md", f"{FULL}; RMSE/MAE — пул строк, уровни RV, ×10⁴",
                                      len(res[h]["keys"]), f"простая (рекомендованная) версия {res[h]['meta']['HAR-J']['label']}; основная строка «{lab} HAR-J» — точная версия рядом с гибридом ((142)); "
                                      "одна версия модели на все три метрики"))
                    continue
                rep, st, src = inp.r("3.9", row, f"h={h}")
                a1 = next((x for x in inp.rmse_a1 if int(x["h"]) == h and x["model"] == a1m), None)
                if key != "qlike_m17" and a1:
                    rep, src, st = a1["rmse_e4" if key == "rmse_e4" else "mae_e4"], "audit/A1_rmse_mae_recompute.csv", "пересчёт A1 (пул строк, 39 488 ключей)"
                fin = res[h]["rows"][m][key] if m in res[h]["rows"] else None
                note = f"гибрид: {res[h]['meta'][m]['label']}; печать — прежний гибрид V1" if m == "Гибрид" else ""
                if m == "HAR-J":  # (142): рядом с гибридом основная строка — точная версия; печать и воспроизведение — числа диссертации
                    fin = res[h]["hjx"]["row"][key]
                    note = f"HAR-J: {res[h]['hjx']['meta']['label']} — точная (сильнейшая) версия рядом с гибридом ((142))" + (f"; рекомендованная — строка «{lab} HAR-J (простая)»" if differs else "")
                out.append(mk("3.8", row, col, inp.o("3.9", row, col), rep, None, fin, st, f"{src}; MET_SPEC.md", f"{FULL}; RMSE/MAE — пул строк, уровни RV, ×10⁴",
                              len(res[h]["keys"]), (note + "; " if note else "") + "одна версия модели на все три метрики"
                              + ("; исправленный столбец не заполняется: версия одна" if m != "HAR-J" else "; исправленный столбец не заполняется")))
    return out


def t39(inp: Inputs, res, snap) -> list:
    out = []
    for h in spec.HS:
        ex = _exact(snap, "HAR-J", h)
        rep, st, src = inp.r("3.3", f"H={h}", "QLIKE")
        out.append(mk("3.9", f"H={h}", "QLIKE HAR-J", inp.o("3.3", f"H={h}", "QLIKE"), rep, ex["m17_full_cal"] if ex else None, res[h]["rows"]["HAR-J"]["qlike_m17"], st,
                      f"{src}; FIX_h{h} (снимок)", FULL, len(res[h]["keys"]), "в блоке Ж-314 такой таблицы нет; это таблица docx 3.3 (девятая по аудиту A1); числа те же, что в docx 3.7 для HAR-J"))
    return out
