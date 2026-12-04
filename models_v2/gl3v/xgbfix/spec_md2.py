"""Дополнение 04.12 (круг 2), после счёта: разделы 5–10 SPEC_SRAVNENIE.md и добавки KLYUCH_CHISLA.md — только из csv. Формулировки нейтральные; все числа читаются из таблиц, слов «значимо» нет
(вместо них — отметка «p Холма < 0,05» / «≥ 0,05»; сканер `scan_significant` ловит любое вхождение)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import spec_calc as C, spec_facts as F
from .spec_md import NAME, f, pv, sg, table

ALPHA = 0.05
CMP_NAME = {"cur_vs_orig_raw": "текущая против исходной без КЛ", "cur_vs_orig_kl1": "текущая против исходной + КЛ1", "cur_vs_orig_rule": "текущая против исходной + КЛ по правилу (24)",
            "curraw_vs_origraw": "текущая без КЛ против исходной без КЛ"}
ORIG_ROW = {"cur_vs_orig_raw": "orig_raw", "cur_vs_orig_kl1": "orig_kl1", "cur_vs_orig_rule": "orig_rule"}
INTRO = ("Дополнение 04.12 (круг 2), после счёта: разделы 5–10 добавлены к готовым разделам 1–4; числа разделов 1–4 не менялись (в разделе 4 добавлен только столбец p Холма). "
         "Все числа ниже — из csv этого каталога; формулировки описательные, решений по ним нет.")


def holm_note(p_holm: float) -> str:
    """Отметка по p Холма (m = 3 горизонта): «< 0,05» или «≥ 0,05»; слов о значимости нет."""
    return "p Холма < 0,05" if p_holm < ALPHA else "p Холма ≥ 0,05"


def scan_significant(text: str) -> list:
    """Строки, где встречается слово «значим…» (в этих документах оно не используется)."""
    return [s for s in text.splitlines() if re.search(r"значим", s, re.I)]


def _cmp_rows(c: pd.DataFrame, windows) -> list:
    out = []
    for r in c.itertuples():
        if r.window not in windows:
            continue
        out.append([int(r.h), CMP_NAME[r.cmp_id], f"{r.a_kl} / {r.b_kl}", r.window, r.n_rows, f(r.m17_a), f(r.m17_b), sg(r.rel_pct), C.word(r.rel_pct), f(r.dm_hln, 3), pv(r.p_one), pv(r.p_rev), pv(r.p_two),
                    pv(r.p_holm), share_text(r.share_of_raw_pct, r.cmp_id)])
    return out


def share_text(share: float, cmp_id: str) -> str:
    """Доля разницы без КЛ: число из csv; «знак меняется» — доля не определена, если знак разницы у исходной с КЛ другой; «—» — для видов без этой доли."""
    if np.isfinite(share):
        return f"{share:.0f} %"
    return "знак меняется" if cmp_id in ("cur_vs_orig_kl1", "cur_vs_orig_rule") else "—"


CMP_HEAD = ["h", "сравнение", "КЛ (тек. / исх.)", "окно", "строк общих", "М17 тек.", "М17 исх.", "разница", "лучше/хуже", "DM (HLN)", "p (тек. лучше)", "p (обратная)", "p двусторонний", "p Холм (m = 3)", "доля от разницы без КЛ"]


def cal_notes(T: dict) -> str:
    """Нейтральные строки под таблицей сравнений (окно full): разница к исходной без КЛ / с КЛ1 / с КЛ по правилу (24) / при той же КЛ, что у текущей; доля из csv."""
    c = T["S6_KAL_PARA"]
    c = c[c["window"] == "full"].set_index(["h", "cmp_id"])
    out = []
    for h in sorted(c.index.get_level_values(0).unique()):
        raw, k1, ru = c.loc[(h, "cur_vs_orig_raw")], c.loc[(h, "cur_vs_orig_kl1")], c.loc[(h, "cur_vs_orig_rule")]
        same = [x for x in (raw, k1) if x["same_kl"] == "да"][-1]
        share = lambda x: share_text(x["share_of_raw_pct"], x.name[1]).replace("%", "% от разницы без КЛ") if np.isfinite(x["share_of_raw_pct"]) else "знак разницы меняется"  # noqa: E731
        out.append(f"- h{h}: разница текущей ({k1['a_kl']}) к исходной без КЛ {sg(raw['rel_pct'])}; с КЛ1 у исходной {sg(k1['rel_pct'])} (остаётся: {share(k1)}; {holm_note(k1['p_holm'])}); "
                   f"с КЛ по правилу (24) ({ru['b_kl']}) {sg(ru['rel_pct'])} (остаётся: {share(ru)}; {holm_note(ru['p_holm'])}); при той же КЛ, что у текущей ({same['b_kl']}), разница {sg(same['rel_pct'])} "
                   f"(исходная {f(same['m17_b'])}, текущая {f(same['m17_a'])}); без калибровки у обеих — {sg(c.loc[(h, 'curraw_vs_origraw')]['rel_pct'])}.")
    return "\n".join(out) + "\n"


def sec_cal(T: dict) -> str:
    r, c, d = T["S6_KAL_RYADY"], T["S6_KAL_PARA"], T["S6_KAL_PRAVILO"]
    s = ("## 5. Калибровка: уравнивание «исходная против текущей» (дополнение 04.12 (круг 2), после счёта)\n\n" + INTRO + "\n\n"
         "Исходный (печатный) ряд — без калибровки. Здесь к нему применена калибровка проекта по закрытым парам t⁺ ≤ d, без переобучения: КЛ1 (та же процедура, что у текущих h1 и h5) и КЛ, которую выбирает правило (24) "
         "на самом ряде по строгому dev (t⁺ ≤ 31.12.2021; толкования (24), (37)). Панель t⁺ режется по дате прогноза ≤ 31.12.2025 при чтении.\n\n### 5.1 Ряды\n\n")
    s += table(["h", "ряд", "КЛ", "id ряда", "строк", "D1 full", "М17 full", "М17 2019", "М17 2022–2025"], [[int(x.h), x.label, x.kl, x.series_id, x.n_rows, f(x.D1_full), f(x.M17_full), f(x.M17_2019), f(x.M17_2022_2025)] for x in r.itertuples()])
    s += (f"\nСверка: текущая, заново откалиброванная из сырого ряда на обрезанной панели, равна ряду версии (макс. |Δ М17| " + f"{r['recal_diff'].max():.1e}".replace(".", ",") + ").\n\n"
          "### 5.2 Текущая против каждой строки исходной (общие строки; окно full)\n\nРазница = 100·(М17 текущей / М17 исходной − 1): отрицательная — текущая лучше. DM — `stat.core.dm_m17`; p — односторонний (текущая лучше), обратный и двусторонний; "
          "Холм по трём горизонтам (m = 3) внутри каждого вида сравнения и окна. «Доля от разницы без КЛ» = разница с калибровкой исходной / разница без КЛ.\n\n")
    s += table(CMP_HEAD, _cmp_rows(c, ("full",))) + "\n" + cal_notes(T)
    s += "\n### 5.3 Те же сравнения: окна 2022–2025 и 2019\n\n" + table(CMP_HEAD, _cmp_rows(c, ("2022-2025", "2019")))
    s += "\n### 5.4 Правило (24) на самом исходном ряде (строгое dev)\n\n" + table(["h", "вариант", "принят", "выбран", "М17 dev", "М17 dev без КЛ", "снижение, %", "лет лучше из 5", "p DM"],
                                                                         [[int(x.h), x.variant, x.accepted, x.selected, f(x.M17_dev), f(x.M17_dev_KL0), f(x.rel_pct_dev, 2), int(x.years_better), pv(x.dm_p1)] for x in d.itertuples()])
    return s


def sec_leaks(T: dict) -> str:
    u = T["S_UTECHKI"]
    s = ("## 6. Особенности исходного ряда, установленные проектом (дополнение 04.12 (круг 2), после счёта)\n\n«Проверено» — шаблон факта найден в указанной строке источника при сборке (и источник прочитан автором листа).\n\n")
    s += table(["id", "факт", "источник (путь:строка)", "проверено", "направление влияния на исходный ряд"], [[x.id, x.fact, x.source, x.verified, x.direction] for x in u.itertuples()])
    return s + "\n" + F.NEUTRAL + "\n"


def sec_bez(T: dict) -> str:
    d = T["S7_BEZ2022"]
    rows = [[NAME[x.spec], int(x.h), x.base_id, x.window, x.n_rows, x.T, x.lag, f(x.m17_x), f(x.m17_base), sg(x.rel_pct), C.word(x.rel_pct), f(x.dm_hln, 3), pv(x.p_one), pv(x.p_rev), pv(x.p_two), pv(x.p_holm), x.note if isinstance(x.note, str) else ""] for x in d.itertuples()]
    s = ("## 7. Окна «без 2022», «2022–2025» и «2023–2025» против точной HAR-J R14 (дополнение 04.12 (круг 2), после счёта)\n\nМ17 на общих строках пары; разница = 100·(М17 XGBoost / М17 HAR-J − 1): отрицательная — XGBoost лучше. "
         "«Без 2022» — годы 2017–2021 и 2023–2025 (ряд с дырой, DM приближённый). Холм по трём горизонтам (m = 3) внутри (спецификация, окно).\n\n")
    s += table(["ряд", "h", "база", "окно", "строк", "T", "лаг", "М17 XGB", "М17 HAR-J", "разница", "лучше/хуже", "DM (HLN)", "p (XGB лучше)", "p (обратная)", "p двусторонний", "p Холм (m = 3)", "примечание"], rows)
    out = []
    for k in ("cur", "orig"):
        for h in (1, 5, 22):
            a = d[(d["spec"] == k) & (d["h"] == h)].set_index("window")
            out.append(f"{NAME[k]} h{h}: full {sg(a.loc['full', 'rel_pct'])}, без 2022 {sg(a.loc['без 2022', 'rel_pct'])}, 2022–2025 {sg(a.loc['2022-2025', 'rel_pct'])}")
    return s + "\nРазница к точной HAR-J по окнам — " + "; ".join(out) + ".\n"


def sec_otbor(T: dict) -> str:
    o = T["S_OTBOR"]
    s = "## 8. Отбор и окна (дополнение 04.12 (круг 2), после счёта)\n\n" + table(["id", "факт", "источник (путь:строка)", "проверено"], [[x.id, x.fact, x.source, x.verified] for x in o.itertuples()])
    return s + ("\nОкна, целиком лежащего вне любого отбора текущих версий, нет: dev 2017–2021 — окно выбора, full 2017–2025 — окно ворот цели и включает dev и 2022–2025; гиперпараметры исходной подобраны по 2018 (он входит в dev и в full). "
                "Строка 2022–2025 — наименее затронутая отбором часть: выбор текущих версий велся только по dev, ворота на full её включают.\n")


def sec_celi(T: dict) -> str:
    c = T["S_CELI"]
    s = ("## 9. Расхождение с целевым документом (дополнение 04.12 (круг 2), после счёта)\n\nЦель — число документа «Бустинги против HAR-J» (минус — бустинг лучше); расчёт — М17 против точной HAR-J R14, окно full, на общих строках; разрыв — расчёт минус цель, п. п.\n\n")
    s += table(["ряд", "h", "цель документа", "источник цели", "расчёт full", "p (XGB лучше)", "p двусторонний", "разрыв, п. п.", "расчёт без 2022", "p двусторонний без 2022", "расчёт 2022–2025"],
               [[NAME[x.spec], int(x.h), sg(x.target_pct, 1), x.target_source, sg(x.full_rel_pct), pv(x.full_p_one), pv(x.full_p_two), f(x.gap_full_pp, 2), sg(x.no2022_rel_pct), pv(x.no2022_p_two), sg(x.w2022_2025_rel_pct)] for x in c.itertuples()])
    cu = c[c["spec"] == "cur"].set_index("h")
    return (s + f"\nЦитата документа (`{c['claim_source'].iloc[0]}`): «{c['claim'].iloc[0]}». По целям XGBoost хуже HAR-J на h5 на {sg(cu.loc[5, 'target_pct'], 1)}, на h22 на {sg(cu.loc[22, 'target_pct'], 1)}; "
            f"по расчёту текущая против точной HAR-J R14: h5 {sg(cu.loc[5, 'full_rel_pct'])}, h22 {sg(cu.loc[22, 'full_rel_pct'])}; без 2022: h5 {sg(cu.loc[5, 'no2022_rel_pct'])}, h22 {sg(cu.loc[22, 'no2022_rel_pct'])}. "
            "Расхождение вынесено вопросом владельцу (класс A, текст диссертации) — `OTCHET.md`, «Требует решения».\n")


def sec_sha(T: dict) -> str:
    v = T["VHODY_SHA"]
    return "## 10. Входы листа (sha256)\n\n" + table(["группа", "путь", "sha256"], [[x.group, x.path, x.sha256] for x in v.itertuples()])


def render_extra(T: dict) -> str:
    """Разделы 5–10 SPEC_SRAVNENIE.md."""
    return "\n" + "\n".join((sec_cal(T), sec_leaks(T), sec_bez(T), sec_otbor(T), sec_celi(T), sec_sha(T)))


def key_extra(T: dict) -> str:
    """Добавка KLYUCH_CHISLA.md: калибровка (окно full), особенности исходного ряда, расхождение с целевым документом."""
    c = T["S6_KAL_PARA"]
    s = "\n## Калибровка: уравнивание (дополнение 04.12 (круг 2), после счёта; окно full, общие строки)\n\n" + table(CMP_HEAD, _cmp_rows(c, ("full",))) + "\n" + cal_notes(T)
    s += "\n## Особенности исходного ряда (дополнение 04.12 (круг 2), после счёта)\n\n" + table(["id", "факт", "источник", "проверено", "направление"], [[x.id, x.fact, x.source, x.verified, x.direction] for x in T["S_UTECHKI"].itertuples()])
    return s + "\n" + F.NEUTRAL + "\n\n" + sec_celi(T).replace("## 9. ", "## ", 1)
