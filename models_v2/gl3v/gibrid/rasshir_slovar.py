"""Z04: словарь новых столбцов для RASSHIR.md — смысл, источник (подстрока пути для поиска sha256 в `SHA_ISTOCHNIKOV_R.csv`), оговорка. Пути — от каталога `~/Developer/`."""
from __future__ import annotations

H = "PhD_Vol_trading_gl3v_harj"
G = "PhD_Vol_trading_gl3v/data/regen/gl3v"
X = "PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK"

# столбец: (смысл, источник, оговорка)
SLOVAR = {
    "f_xgb_opora_exp": ("опора XGBoost без деревьев (лог-HAR lxc62g), форма exp(ŷ) — без поправки s²", f"{X}/opora_k14/opora_lxc62g_h*.parquet; Y2026 — period2/opora_lxc62g_h*.parquet",
                        "числа источника нет (в панели есть форма версии `f_xgb_opora`, совпала с запиской); якорь 2015, 2016 — честно по дате; Y2026: ŷ якоря 2026 есть, формы — нет"),
    "f_st": ("прежняя опора `st` без деревьев, форма T2v: exp(ŷ + s²_в/2)", f"{X}/opora_k14/opora_st_h*.parquet + {X}/ostatki/T28st_0/*",
             "собрана формулой T2v из готовых файлов (s²_в — дисперсия остатков валидации якорей 2017…Y, ddof=1; обучения нет); якорь 2026 — остатков нет, ряда нет"),
    "f_st_exp": ("та же опора `st`, форма exp(ŷ)", f"{X}/opora_k14/opora_st_h*.parquet", "годится и для 2015–2016; h22, якорь 2015 (113 пар): есть прогнозы ≈ 4e-10, М17 2015 года огромен"),
    "f_harj_ras": ("HAR-J K14 с расширяющимся окном", f"{H}/data/regen/gl3v/HARJ/OKNO2/O2.RAS.*", "2017–2020 побитно равна K14; T2019 равна K14; справочный счёт, не отбор"),
    "f_harj_toch": ("прежняя «точная» HAR-J выпуска R14 (КЛ1)", f"{G}/KAL/KAL.HARJ.KL1.full.h1; T1/T1c10.E1.KL1.full.h5; UPR8/UPR8.HJ22.N1_full",
                    "h1 с КЛ1 (f_s0), h5 КЛ1, h22 UPR8.HJ22.N1; T2019: файлы `T2019.HARJ.exact_h{1,5}` (числа нет), h22 — нет; 2026 только h1"),
    "f_harj_k11": ("прежняя базовая HAR-J K11.Jl15", f"{H}/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_*", "строка сравнения, не отбор"),
    "f_lgbm_bs": ("LightGBM h22 без дивидендного сигнала", "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_*_h22.parquet", "только h22; в базовой панели h22 — версия с сигналом (`announce_pit ≤ d`)"),
    "f_gru": ("GRU с калибровкой КЛ1 (f_s0)", f"{G}/KAL/KAL.GRU.KL1.full.h*; T2019/T2019.GRU_h*", "T2019: файл `T2019.GRU_h*` (числа М17 нет); весь выигрыш h22 даёт калибровка уровня"),
    "f_lstm": ("LSTM с калибровкой КЛ1 (f_s0)", f"{G}/KAL/KAL.LSTM.KL1.full.h*; T2019/T2019.LSTM_h*", "как GRU"),
    "f_harc": ("HAR-C с КЛ1: h5 — готовый ряд, h22 — сырой ряд × множитель `kal.pit.factor(KL1)` по закрытым парам", f"{G}/KAL/KAL.HARC.KL1.full.h5; T1/T1c9.HARC22.full.h22; T2019/T2019.HARC.both_h5",
               "h22: готового ряда с КЛ1 нет, множитель — код выпуска R14, обучения компоненты нет; h1 нет; h22 только full"),
    "f_h1_harj": ("прогноз HAR-J h1 на ту же дату d (известен на d)", "панель h1 (Z01)", "в панелях h5 и h22; столбцы f_h1_{harj,lgbm,xgb,xgb_opora}"),
    "f_h5_harj": ("прогноз HAR-J h5 на ту же дату d", "панель h5 (Z01)", "в панели h22; столбцы f_h5_{harj,lgbm,xgb,xgb_opora}"),
    "s_ur22": ("ln RV_d − среднее ln RV за 22 дня (включая d)", f"{X}/period2/matrica_234_period2.parquet", "окно 22/66/252 торговых дня бумаги; неполное окно или rv ≤ 0 → NaN (без подстановок)"),
    "s_rang252": ("доля из последних 252 значений ln RV, не больших ln RV_d", f"{X}/period2/matrica_234_period2.parquet", "NaN, пока нет 252 значений"),
    "s_skachok": ("доля скачковой компоненты дня jump_d / rv_d (0…1); `s_skachok_flag` — доля ≥ 0,5", f"{X}/period2/matrica_234_period2.parquet", "порог 0,5 задан до счёта"),
    "s_rynok": ("среднее ln RV дня d по бумагам даты (не менее 12 бумаг); `s_rynok_otkl` — отклонение от среднего за 252 даты", f"{X}/period2/matrica_234_period2.parquet", "ряд дат: выходные сессии 2025–2026 входят"),
    "s_razbros": ("ст. откл. (ddof=1) ln f трёх компонент (HAR-J, LightGBM, XGBoost) на строке", "панель Z01", "в PRED2017 — NaN (компонент нет)"),
    "dow_d": ("день недели даты прогноза (0 = пн … 6 = вс); `dow_tp` — даты цели", "даты панели", ""),
    "vyh_d": ("сессия выходного дня (DSVD) в дату прогноза; `vyh_tp` — в дату цели", "docs/issledovaniya/2026-10-30_kalendar_moex_2025_2026.csv",
              "`kal_*` = 1, если дата есть в календаре MOEX (2025–2026); до 2025 календаря нет, флаг 0 выведен из года (DSVD-сессий не было); дата публикации календаря в репозитории не найдена — допущение «известен заранее»"),
    "div_s_okno": ("строгое правило: событие (дата гэпа) в (d, tp], известность = max(announce_pit, реестр − 10 дней) ≤ d; `div_s_gap_tp` — гэп ровно в tp; `div_s_g` = ln(1 − ΣDPS/P_d); `div_s_g2` = g²",
                   "docs/issledovaniya/div_sverka_svod.csv через `t4k1s.events.load` (строгий набор Д8)", "g = NaN, если ΣDPS/P_d ∉ (0,1) (g² = 0, как в K1); в h22 `div_s_gap_tp` ≡ 0"),
    "div_m_okno": ("мягкое правило: известность = `announce_pit ≤ d`; столбцы `div_m_*` как `div_s_*`", "то же", "справочно: `announce_pit` — дата рекомендации совета директоров, не решения собрания"),
    "cbr_okno": ("в (d, tp] есть заседание, известное на d (`known_from ≤ d`); `cbr_dni_do` — календарных дней до ближайшего известного заседания после d", "data/calendar/cbr.csv",
                 "плановые известны с 1 января года (`known_from`); внеплановые — со своей даты, вперёд d не попадают; NaN в конце декабря (календарь следующего года ещё не известен)"),
    "f_harc_syroj": ("PRED2017: HAR-C h5, шаг 2016, ряд без КЛ1", f"{G}/T1/T1-C3B-HARC-F_h5.parquet", "правило обучения шага 2016 в источнике не проверено"),
    "f_xgb_tree_val_nechisto": ("PRED2017, НЕ ЧИСТО: валидационные прогнозы деревьев версии XGBoost по 2016 году, exp(ŷ)", f"{X}/ostatki/T28lxc62gv100 (h1), T28lxc62gv25 (h5, h22)/*_2017",
                                "итоговая модель якоря 2017 обучена и на этом году; в сравнениях как честная — не использовать"),
    "f_lgbm_blok_nechisto": ("PRED2017, НЕ ЧИСТО: блок остановки LightGBM h1 по 2016 году, среднее трёх зёрен", "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/h1/N.dev.parquet (part = tr_es)",
                             "по этим строкам выбрано число деревьев; только h1"),
}
