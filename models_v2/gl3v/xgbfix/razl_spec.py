"""Лист Р: описание узлов 0–7 (порядок записан до счёта, PRAVILA.md §4, коммит 322387efc — не менять) и источники.

Что узел представляет — выписано из карточек; число деревьев и входов у узлов с рядом — из служебных json (`razl_data.meta`), у остальных — из отчётов (путь рядом).
«не найдено» — факта в файлах нет; оценок не даётся.
"""
from __future__ import annotations

NODES = (0, 1, 2, 3, 4, 5, 6, 7)
C1 = "docs/otchety/gl3v/T2/C1_CARD.md"
C1D = "docs/otchety/gl3v/T2/C1/C1_DEV.md"
S2F = "docs/otchety/gl3v/T2/S2/S2_FULL.md"
S2C = "docs/otchety/gl3v/T2/S2/S2_CARD.md"
S5C = "docs/otchety/gl3v/T2/S5/S5_CARD.md"
S5D = "docs/otchety/gl3v/T2/S5/S5_DEV.md"
S5F = "docs/otchety/gl3v/T2/S5/S5_FULL.md"
U8 = "docs/otchety/gl3v/UPR8/UPR8.md"
LAD = "docs/plany/lestnicy/XG5/LESTNICA.md"
HARJ_D0 = "rv_d0, rv_w0, rv_m0, jump, jump_annualized, jump_lag1, jump_lag5, jump_lag22"
NF = "не найдено"

# series — ключ ряда (`razl_data.SERIES`); variant — как узел стоит на лестнице A (raw — без калибровки, kl1 — с КЛ1); ver_id — id версии в манифесте/отчётах
SPEC = {
    0: dict(series="PRINT", variant="raw", ver_id="печатный ряд xgboost_h5_annual", name="исходная: печатный ряд диссертации",
            inputs="234 (23 собственных + 99 индексов + 80 мировых + 32 макро; внешние с утечкой лага 0 — гипотеза H-1; пропуски — медиана обучающей части, остаток NaN и inf → 0)", inputs_n="234", depth="10",
            trees=NF + " (логов best_iteration нет, C1_CARD §1.6 п. 1); потолок 96, ранняя остановка patience 50", seeds="1 (random_state 42)",
            refit="каждый год (расширяющееся окно; обучение — годы < Y−1 без очистки по t⁺, ES по году Y−1)", calib="нет",
            change="— (начало пути)", multi="нет", src=f"{C1} §1.1; moex_volatility/models/xgboost/params_h5.json"),
    1: dict(series="T2FULLR2", variant="raw", ver_id="T2-FULL.r2 (= X4a.r2)", name="цикл 1 T2, основное решение r2",
            inputs="234 (внешние 211 — features_pit_v3, as-of без утечки; NaN не заполняются)", inputs_n="234", depth="6",
            trees=None, trees_tail="; потолок ES 1000", seeds="3 (42–44)",
            refit="каждый год; обучение t⁺ ≤ 31.12.(Y−2), ES по блоку Y−1 (split p1), без дообучения на всех парах", calib="нет (в манифесте справочно KL4)",
            change="четыре изменения сразу: (а) внешние признаки as-of без утечки (X1a: 211 из features_pit_v3) и пропуски: у печатного ряда NaN заполнены медианой обучающей части (`moex_volatility/results/final/code/00_prepare_data.py:69–78`), "
                   "остаток NaN и inf → 0 (`walk_forward_full.py:51–52`); у узла 1 NaN остаются NaN (родная обработка XGBoost, `C1_CARD.md:93`); (б) очистка перекрытия по t⁺ в обучении и ES (X2a); "
                   "(в) HP json (глубина 10, lr 0,0123, mcw 1, α 6,07, 96 деревьев) → HP-H0 (глубина 6, lr 0,04, subsample 0,7, colsample 0,6, mcw 20, α 0,1, λ 1) с ES-потолком 1000 (X4a); "
                   "(г) 1 зерно → 3 — источником эффекта не является: потери зёрен усредняются, ансамбля прогнозов нет (справочная строка «узел 1, одно зерно 42» — `RAZL_SPRAV.csv`). "
                   "Дообучение на всех парах (X2b/X3) в итог цепочки не вошло (split p1); число входов 234 прежнее",
            multi="да", src=f"{C1D} (разд. «T2-F: исправления», итог FREEZE: X4a.r2, split p1, es1000, HP-H0, цель abs); docs/otchety/gl3v/T2/C1/TABLES_C1_h5.r2.md; {C1} §1.1, §3.1 (X1a, X2a, X4a); data/regen/gl3v/T2/T2-FULL.r2_h5_meta.json#spec"),
    2: dict(series="KVR2", variant="raw", ver_id="T2U.Kv.r2", name="упрощение входов цикла U",
            inputs=f"8 ({HARJ_D0})", inputs_n="8", depth="6", trees=None, trees_tail="; листьев 4787 (2615–9314) по S2_FULL.md; потолок ES 1000", seeds="3 (42–44)",
            refit="каждый год; ES по блоку Y−1, потолок 1000, без дообучения", calib="КЛ1 (версия)",
            change="234 → 8 входов (собственные: дневная, недельная и месячная RV, скачок и его годовая форма и три лага); остальное как узел 1 (по служебным json в spec различается только `cols8`)",
            multi="нет", src=f"{S2C} §0; {S2F} (строка T2U.Kv.r2, сложность); data/regen/gl3v/U/T2U.Kv.r2_h5_meta.json#spec"),
    3: dict(series="D1", variant="raw", ver_id="T2S2.D1", name="глубина 1 (пни), лестница S2",
            inputs=f"8 ({HARJ_D0})", inputs_n="8", depth="1", trees=None, trees_tail="; листьев 822 (218–1854) по S2_FULL.md; потолок ES 1000", seeds="3 (42–44)",
            refit="каждый год; ES по блоку Y−1, потолок 1000", calib="КЛ1 (версия)",
            change="глубина 6 → 1 (деревья-пни); больше ничего: HP-H0, входы, потолок ES и схема обучения те же (по `D1_h5.json` и `t2s2/calc.py` ступень «без упрощения» равна узлу 2 побитно); число деревьев ES вырастает ≈ 106 → 411",
            multi="нет", src=f"{S2C} §2; {S2F} (строка T2S2.D1, сложность); data/regen/gl3v/U/T2S2/D1_h5.json#hp"),
    4: dict(series="K2", variant="raw", ver_id="T2S5.K2", name="сочетание вершин F7 + T200, лестница S5",
            inputs="7 (rv_d0, rv_w0, rv_m0, jump, jump_lag1, jump_lag5, jump_lag22)", inputs_n="7", depth="1", trees=None, seeds="3 (42–44)",
            refit="каждый год; ES по блоку Y−1, потолок 200", calib="КЛ1 (версия)", change="два изменения: 8 → 7 входов (без jump_annualized, F7) и потолок ES 1000 → 200 (T200)",
            multi="да", src=f"{S5C} §3.2; {S5D} (строка T2S5.K2); {S5F}"),
    5: dict(series="I5", variant="raw", ver_id="UPR8.XG5.I5", name="5 входов по total_gain, лестница UPR8",
            inputs=None, inputs_n="5", depth="1", trees=None, seeds="3 (42–44)",
            refit="каждый год; ES по блоку Y−1, потолок 200; на якоре два обучения (отбор входов и итоговое)", calib="КЛ1 (версия)",
            change="7 → 5 входов: верхние по total_gain модели якоря (набор определяется на каждом якоре)", multi="нет", src=f"{U8} (строка UPR8.XG5.I5); {LAD} §2"),
    6: dict(series="XL6", variant="raw", ver_id="LAD.XG5.XL6.К0", name="4 фиксированных входа, лестница LAD",
            inputs=None, inputs_n="4", depth="1", trees=None, seeds="3 (42–44)", refit="каждый год; ES по блоку Y−1, потолок 200; одно обучение на якорь",
            calib="нет (К0)", change="5 → 4 входа, фиксированных (rv_d0, rv_w0, rv_m0, jump), без отбора по total_gain; обучений на якоре 2 → 1", multi="нет",
            src=f"{LAD} §2 (строка XL6); models_v2/gl3v/lest_xg5/spec.py (STEPS)"),
    7: dict(series="XL6", variant="kl1", ver_id="LAD.XG5.XL6.К1", name="калибровка КЛ1 над XL6",
            inputs=None, inputs_n="4", depth="1", trees=None, seeds="3 (42–44)", refit="как узел 6", calib="КЛ1 (по закрытым парам t⁺ ≤ d)",
            change="КЛ1 над рядом узла 6 (новых обучений нет)", multi="нет", src=f"{LAD} §2, §6; models_v2/gl3v/lest_xg5/spec.py (KL_OF)"),
}
