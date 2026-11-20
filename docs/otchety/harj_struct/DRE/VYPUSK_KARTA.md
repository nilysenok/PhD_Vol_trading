# Карта выпуска W15-DRe (и W15-DRr, W9-U1n) вперёд после 10.11.2026 — Ж-301, раздел F

Формат `"v": "dre-vypusk-karta-1"`. Автор — `arhitektor`. Составлено 20.11.2026, 17:01–17:3x MSK по `date` (пятница; сессия 20.11 ещё идёт).
Статус: только чтение кода, метаданных и sha. Прогнозов на новых датах нет. QLIKE нет. Загрузки нет. Переобучения нет. Значения RV и цен новых дней не читались.
Читались только столбцы дат (`begin`, `d`, `t_plus`, `target_date`, `date`, `refit_date`), схемы parquet и байты файлов (для sha).
Скрипты сверки лежат в scratchpad `…/55c27e01-…/scratchpad/dref/`: `last_dates.py`, `sessions.py`, `closure.py`, `artifacts.py`, `frz_cmp.py`, `schema.py`, `doc_chk.py`. Гейты — `DRE/GATES_F.md`.

## Итог
- **Готового пути выпуска DRe, DRr и W9-U1n вперёд нет.**
  - Ряд W9-U1n и всё, что выше него, — исторические проходы на фиксированном кадре из 2198 пар D_M (последняя пара: d 2026-11-09, t⁺ 2026-11-10).
  - Загрузчики кадров сверяют sha `rck.parquet`, списков дат и опор, поэтому на новой дате откажут.
  - Сами помесячные процедуры (`walk`) от кадра не зависят. Их можно вызвать импортом на продлённом кадре без правки.
- **Штатный выпуск вперёд (Ж-248) есть только у нижних звеньев: K1, K2, K3, склад V7, z, cfg8, X1, ZB.**
  - Он разовый: последняя сессия зашита (`LAST_SESSION` = 2026-11-10), замок `OPENED_HARJ_FWD_r2.json` уже стоит.
  - Для дат после 10.11 нужен новый раунд с тем же кодом узлов.
- **Последние данные во всех складах — сессия 2026-11-10** (бары SBER, 16 бумаг, IMOEX; RV; все склады). Новых сырых данных после открытия 11.11 в репозитории нет.
- **Первая честная цель — t⁺ = 2026-11-30 (пн).** Это план и оценка. Выпуск d = 2026-11-27 (пт) после закрытия основной сессии, запись до 23:59 того же дня. Условия перечислены в разд. 3.а.
- **Даты t⁺ с 2026-11-11 по 2026-11-27 (13 сессий) — ретроспективные.**
- **Верхняя граница без новых годовых артефактов — пары с d ≤ последней сессии 2026 г.** Для переоценки в январе 2027 нужны три артефакта, которых нет:
  - энкодер TCN-w5 2027;
  - И2 2027 для K2 и K3;
  - θ^2027 склада W1-A.

  Это решение класса A (разд. 6, ❓ 1).

## 1. Цепочка входов прогноза W15-DRe на цель t⁺ (выпуск после закрытия сессии d)

**Формулы конечного прогноза** (из кода; карточки `W15/DR/CARD.md`, `W9/X/CARD.md`):
- **DRe и DRr:** ln F_DRe,d = ln W9_d + clip(θ̂₀ + θ̂₁ z̃_d; min_T h, max_T h) − ln mean_T e^{h}.
  - Вход x_d: у DRe — E_перест[D]/RV дня d, у DRr — D/RV.
  - θ̂ месяца: `wq_model.fit_point`, λ_L = 0,25.
  - Пул: пары t⁺ ≤ D, D — первый торговый день месяца; включение при ≥ 630 парах.
  - До включения и в маске F = W9 копией.
- **W9-U1n:** ln W9_d = ln F_A,d + clip(X_d b̂; min_T, max_T) − m_T.
  - b̂ месяца — параметры W8-U1: гребень МНК ln(RV/F_A), X = [1, z̃₁..₃, z̃²/s].
  - z — склад K дня d.
  - F_A — W1-A1.
- **W1-A1 (опора F_A):** F_A = W5-G(X1_A(M, C_A)).
  - C_A — процедура R (форма CKZ) над cfg8·𝓜_K с признаком склада состояний W1-A.
  - Слои X1 и W5-G пересчитываются над C_A (`a_layers.layers`).
  - M = √(K2·K3).
  - В дни без признака C_A := C S-RCK.
- **S-RCK (`rck`):** та же процедура R без признака, слои X1 и W5-G над C_R.
  - DR и W9 берут у него кадр: даты D_M, пары (d, t⁺) и цель RV t⁺ («rv = rck побитно»).
  - W1-A берёт у него C для дней без признака.

| № | Звено | Что даёт следующему | Код (боевой путь) | Штатный выпуск вперёд | Заморожено / сохранено (sha256, 16) | Вход | Переоценка | Доступно к |
|---|---|---|---|---|---|---|---|---|
| Z0 | Бары SBER M10 (архив + fwd), IMOEX, 16 бумаг пула | всё ниже | `models_v2/s17/fwd_src.py` (`Src.bars/begins/index_days`, обрезка begin ≤ d 18:40) | **нет на даты > 2026-11-10**: пути файлов и `LAST_SESSION` = 2026-11-10 зашиты; загрузчики `scripts/dannye/fwd_sber_m10.py`, `fwd_mkt_m10.py` разовые (FROM 2026-02-20, TILL/OUT зашиты) | архив SBER b451cb48473ac15c, fwd SBER d44469b4897a25c5, IMOEX cadc3e41cda11533 | ISS candles (бесплатно, без ключа) | — | d 18:50 (последний бар 18:40 закрывается в 18:50) + задержка ISS (❓ 2) |
| Z1 | Календарь канонических дней (правило IMOEX), t⁺ = следующий канонический день | пары (d, t⁺), RV | `models_v2/daily.build_daily`, `models_v2/s17/fwd_cal.build_cal(cut, src)` | частично: cut-параметр есть, источник — Z0 | `data/fwd/models/calendar.parquet` 6fc6fb60b8625f85 | begin SBER, IMOEX | каждый d | d 18:50 |
| Z2 | **K1** HAR-J (архивный) | склад K (z₁ = ln RV/k1), Z cfg8 | `models_v2/s17/fwd_k1.py` → `s10/hp_har` | **да (Ж-248, Л2), разовый раунд** | `data/fwd/models/k1.parquet` 4092d6080c98de9d, `new/k1.parquet` c1e4b23d67eebf72 | дневной ряд SBER | МНК каждый d | d вечер |
| Z3 | **K2** XGBoost, **K3** LightGBM (архивные) | M = √(K2·K3), Z cfg8 | `models_v2/s17/fwd_k23.build_k23(cut, src)` (`hp_k23_world`, `hp_k23_calc`) | **да (Ж-248), разовый; И2 есть только по 2026 г.** (`k23_meta_SBER.json` d2d3c2f52041d3f1); `build_k23` берёт календарь по `LAST_SESSION` | `k23.parquet` 61f0548e385ebeb2, `new/k23.parquet` 0ff9ca293639f538 | бары SBER, 16 бумаг, IMOEX | переобучение каждый d (≈ 21 с на d, Л2) | d вечер |
| Z4 | Склад V7, X_w5, e_d, s_d | z, cfg8, X1 (состояние s) | `models_v2/s17/fwd_store.py` (`build_store`, `build_xw5`, `build_states`) | да (в бегуне открытия; на диск — только архив ≤ 2026-02-27) | `store.npz` 7495791933f2c561, `X_w5.npz` 6f61b4ce7487eb07, `state_es.parquet` 4ca82999bc8a6fb8 | бары SBER | каждый d | d вечер |
| Z5 | z энкодера TCN-w5 **2026** (5 seeds) | cfg8 | `models_v2/s17/fwd_z.py` (веса и PCA артефакта, без обучения; строки до конца 2026 г.) | **да до 2026-12-31**; энкодера 2027 нет | `stageA/tcn_w5_2026_s0…4.npz` (разд. 4) | склад Z4 | — | d вечер |
| Z6 | **cfg8** (MoE-B с якорем на бустинги) | C в X1; cfg8·𝓜 в S-RCK и W1-A | `models_v2/s17/fwd_cfg8.py` (`v7_3_cfg.run_cfg` полный ход ≈ 90 с, `v7_1m_wf._refit`) | **да (Ж-248)**, разовый | `cfg8.parquet` 9b7062774189ad89, `new/cfg8.parquet` c3a658bb8fdc7ad2 | K1, K2, K3, z, RV | первый торговый день месяца; z — энкодер года переоценки | d вечер |
| Z7 | **X1** (доверие π над M и cfg8) | π и уровень в потере R; окно M | `models_v2/s17/fwd_x1.py` → `s15/de_e1_state.run` | **да (Ж-248)**, разовый | `E1/x1.parquet` 56d9351607780959, `new/x1.parquet` 12c2b3614fd2a63b | M, cfg8, e_d, RV закрытых пар | π каждый d; α помесячно | d вечер |
| Z8 | **W5-G** (β·gap^PIT над X1) | β·g в потере R; слой над C_R и C_A | `models_v2/s16/x1_w5_gap.walk`, `x1_w5_gap_cal.gap_pit`; окно M `x1_w3_core.load` (архив + `new/`, 2198 пар; продление требует нового окна) | **нет** | `harj_x1/W5/w5g.parquet` 0ae40e1bcc7691e1; календарь `docs/otchety/harj_x1/W5_CALENDAR_PIT.csv` dffffef8dbbee611 (строки до 2026-11-08) | X1, RV, календарь, известный на d 18:40 | β помесячно | d вечер |
| Z9 | C: рыночный PIT-фактор (16 бумаг + IMOEX); CM-признаки компонент | 𝓜_K в S-RCK и W1-A | `models_v2/s18/c_data.build_inputs(cut)`, `c_factor` (окно 120 сессий, LAG 1), `c_run`; `models_v2/s18/cm_feat.build(cut)` | **нет** (cut-параметр есть; источник — Z0; `cm_feat` сверяет sha `C_sessions`) | `harj_struct/C/C_sessions.parquet` c71410531eec3275, `CM/feat.parquet` e31691e0d0dfff1f | бары 18 инструментов | каждый d | d вечер |
| Z10 | **S-RCK** (`rck`) | кадр D_M, цель RV t⁺, C для маски W1-A | `models_v2/s18/r_walk.walk_variant("rck", ctx)`, `r_walk_ctx.make_ctx("CK")`, `r_loss`, `cm_model`, `a_layers.layers` | **нет** | `harj_struct/R/rck.parquet` 97d6fff21834f09e (константа `wf_data.RCK_SHA`) | cfg8, CM, X1, W5-G, RV | первый торговый день месяца: Λ = {0; 1e-1; 1e-2; 1e-3}, блоки 3×126, допуск ≥ 2 из 3, пул ≥ 630 | d вечер; день переоценки дольше (❓ 4) |
| Z11 | Склад состояний W1-A (L^dyn, L^stat, L^perm, L^G) | признак y процедуры W1-A | `models_v2/s18/wa_data.py` (`prepare`, `build`; θ^Y = `wa_filt.fit` по сессиям < 01.01.Y) | **нет**; `YEARS` = 2018…2026 — **θ^2027 нет** | `W1/A/state/wa_state.parquet` d2f65272faab975b | бары SBER | θ^Y раз в год (Y — год даты переоценки) | d вечер |
| Z12 | **W1-A1** (F_A) | опора W8-U1 и W9 | `models_v2/s18/wa_walk.walk(ctx, F, "dyn", ref)`, `wa_model`, `a_layers.layers` | **нет** | `W1/A/W1-A1.parquet` 6dc5a72b6c9ac0bd (`wu_walk.A_SHA`) | ctx S-RCK, склад Z11, cfg8, X1, W5-G, C rck | первый торговый день месяца (протокол R) | d вечер |
| Z13 | Склад K `wk-1` (z₁ = ln RV/k1, z₂, z₃) и маска K1a | x W8-U1 / W9 | `models_v2/s18/wk_data.build_cut(cut)`; маска — `wk_walk` (`wk1a`) | **нет** (cut-параметр есть) | `W3/K/store/wk_store.npz` d377b46b168f986c | бары SBER, K1 с target_date = d | каждый d | d вечер |
| Z14 | W6-Q2 | только формально: `wu_walk.load_base` сверяет sha и даты; для ряда wu1 не используется (нужен wu1t) | `models_v2/s18/wq_walk.py` | **нет** | `W6/Q/W6-Q2.parquet` 7f744becc09cf13d | S-RCK | — | — |
| Z15 | **W8-U1** (b̂ месяца, p0…p6) | b̂ для W9 | `models_v2/s18/wu_walk.walk(D, "wu1")` (`wq_model.fit_ln`, λ_L 0,25, λ_Q 0,5) | **нет** | `W8/U/W8-U1.parquet` 2a37fcb4e6af0bc1 (`wx_walk.SRC`) | F_A, склад K, RV закрытых пар | первый торговый день месяца | d вечер |
| Z16 | **W9-U1n** (опора F⁰ DR) | W9_d | `models_v2/s18/wx_walk.walk(D, "wx1n", src=params)`, `ws_model.final` | **нет** | `W9/X/W9-U1n.parquet` 4e62699af63a7640 (`wdr_walk.W9_SHA`) | F_A, склад K, b̂ W8-U1 | m_T и границы — помесячно | d вечер |
| Z17 | Склад `wdr-1` (D, E_перест[D] по 1000 перестановкам, se) | x_d DRe / DRr | `models_v2/s18/wdr_data.build_cut(cut)` (поток `default_rng([84199, ordinal(d)])`) | **нет** (cut-параметр есть; `wdr_walk.STORE_SHA` зашит на 3124 сессии) | `W15/DR/store/wdr_store.npz` 808ed3874bf29958 | бары SBER основной сессии дня d, дни IMOEX | каждый d | d вечер |
| Z18 | **W15-DRe**, **W15-DRr** | прогноз | `models_v2/s18/wdr_walk.walk(D, "wdre" / "wdrr", pool)`; `frame()` сверяет sha rck, W9, склада и списков дат | **нет** | `W15-DRe.parquet` dcc859704b29308d, `W15-DRr.parquet` 6d2120c062b6f051 | W9, склад wdr, RV закрытых пар (rck) | θ̂, m_T, границы — первый торговый день месяца | d вечер |

ZB, ZB0, W5-Ga/Gb, W1-A1a/b, W8-U1c/e/t, W9-U1ne и W15-DR1 в выпуск DRe, DRr, W9 не входят.

Чтобы выпустить d, нужно продлить все звенья Z0–Z18, кроме Z14. Z14 не нужен, если новый загрузчик кадра W8-U1 не будет требовать W6-Q2: это изменение загрузчика, а не процедуры.

**Помесячные параметры ноября 2026 г. уже сохранены** в строках рядов (переоценка 2026-11-02):

| ряд | колонки параметров ноября |
|---|---|
| `rck` | `lam`, `th_*`, `gam_*`, `c`, `m` |
| W1-A1 | `lam`, `gam_*`, `th_*`, `th_a`, `c`, `m` |
| W8-U1 | p0…p6 |
| W9-U1n | k = −m_T |
| W15-DRe | p0, p1, k |
| w5g | `beta` |

Поэтому для d с 2026-11-11 по 2026-11-30 никакой переоценки не нужно — только дневные входы и пересчёт слоя π.

Для d ≥ 2026-12-01 нужна плановая переоценка всех помесячных звеньев на парах с t⁺ ≤ 2026-12-01. В её пул входят пары с t⁺ 2026-11-11…2026-12-01: это закрытое прошлое, а не будущее.

## 2. Данные: последние даты складов, происхождение, пополнение

Выход `python3 …/dref/last_dates.py`, 20.11.2026, rc 0. Даты — максимум по столбцу, строк — число строк файла.

| склад | sha256 (16) | строк | первая … последняя дата | как получен |
|---|---|---|---|---|
| `data/iss_check/bars_10m_full/SBER.parquet` | b451cb48473ac15c | 206591 | begin 2014-06-02 10:00 … 2026-02-27 23:40 | архив ISS (Rust `moex_iss`, не запускать) |
| `data/fwd/sber_m10/SBER_m10_fwd.parquet` | d44469b4897a25c5 | 21598 | begin 2026-02-28 09:50 … 2026-11-10 23:40 | `scripts/dannye/fwd_sber_m10.py`, 11.11.2026 00:06–00:07, 45 страниц ISS |
| `data/fwd/sber_m10/rv_fwd_SEALED.parquet` | 1f13d53407e983ea | 179 | date 2026-03-02 … 2026-11-10 | тот же загрузчик (`build_daily`) |
| `data/iss_check/index_10m/IMOEX.parquet` | cadc3e41cda11533 | 159013 | begin 2014-06-02 10:00 … 2026-02-27 18:50 | архив ISS |
| `data/fwd/mkt_m10/IMOEX_m10_fwd.parquet` | 967bd294ed0c6c62 | 12175 | begin 2026-03-02 09:50 … 2026-11-10 23:50 | `scripts/dannye/fwd_mkt_m10.py`, 11.11.2026 00:27–00:33, 17 инструментов |
| `data/fwd/mkt_m10/*_m10_fwd.parquet` (16 бумаг + IMOEX) | — | — | максимум begin 2026-11-10 23:40 (бумаги) / 23:50 (IMOEX) | то же |
| `data/fwd/models/calendar.parquet` | 6fc6fb60b8625f85 | 3124 | date 2014-06-02 … 2026-11-10; t_plus … 2026-11-10 | `fwd_cal --write` (Л1) |
| `data/fwd/models/new/k1.parquet` | c1e4b23d67eebf72 | 180 | d … 2026-11-09; target_date 2026-03-02 … 2026-11-10 | открытие r2, 11.11 08:50–08:55 |
| `data/fwd/models/new/k23.parquet` | 0ff9ca293639f538 | 180 | date … 2026-11-09; t_plus … 2026-11-10 | то же |
| `data/fwd/models/new/cfg8.parquet` | c3a658bb8fdc7ad2 | 180 | d … 2026-11-09; t_plus … 2026-11-10 | то же |
| `data/fwd/models/new/x1.parquet` | 12c2b3614fd2a63b | 180 | d … 2026-11-09; t_plus … 2026-11-10 | то же |
| `data/fwd/models/store.npz` | 7495791933f2c561 | 2944 дней | days 2014-06-02 … 2026-02-27 | `fwd_store --write` (только архив; новые дни — в памяти бегуна) |
| `data/fwd/models/z_tcn2026_s0.npz` | 5791b79625644f0c | 2925 дней | days 2014-07-01 … 2026-02-27 | `fwd_z --write` (только архив) |
| `data/regen/harj_x1/W5/w5g.parquet` | 0ae40e1bcc7691e1 | 2198 | d … 2026-11-09; t_plus … 2026-11-10; refit_date … 2026-11-02 | `x1_w5_gap --write` (окно M) |
| `data/regen/harj_struct/C/C_sessions.parquet` | c71410531eec3275 | 6248 | d 2014-06-02 … 2026-11-10 (3124 сессии × k_factors 1, 2) | `c_run --write` |
| `data/regen/harj_struct/CM/feat.parquet` | e31691e0d0dfff1f | 3124 | d 2014-06-02 … 2026-11-10 | `cm_feat --write` |
| `data/regen/harj_struct/R/rck.parquet` | 97d6fff21834f09e | 2198 | d … 2026-11-09; t_plus … 2026-11-10; refit_date … 2026-11-02 | `r_walk --run rck` |
| `data/regen/harj_struct/W1/A/state/wa_state.parquet` | d2f65272faab975b | 3124 | date 2014-06-02 … 2026-11-10 | `wa_data --write` |
| `data/regen/harj_struct/W1/A/W1-A1.parquet` | 6dc5a72b6c9ac0bd | 2198 | d … 2026-11-09; t_plus … 2026-11-10; refit_date … 2026-11-02 | `wa_walk --run W1-A1` |
| `data/regen/harj_struct/W3/K/store/wk_store.npz` | d377b46b168f986c | 3124 | dates 2014-06-02 … 2026-11-10 | `wk_data --write` |
| `data/regen/harj_struct/W8/U/W8-U1.parquet` | 2a37fcb4e6af0bc1 | 2198 | d … 2026-11-09; t_plus … 2026-11-10 | `wu_walk --run wu1` |
| `data/regen/harj_struct/W9/X/W9-U1n.parquet` | 4e62699af63a7640 | 2198 | d … 2026-11-09; t_plus … 2026-11-10 | `wx_walk --run wx1n` |
| `data/regen/harj_struct/W15/DR/store/wdr_store.npz` | 808ed3874bf29958 | 3124 | dates 2014-06-02 … 2026-11-10 | `wdr_data --write` |
| `data/regen/harj_struct/W15/DR/W15-DRe.parquet` | dcc859704b29308d | 2198 | d … 2026-11-09; t_plus … 2026-11-10 | `wdr_walk --run wdre` |
| `data/regen/harj_struct/W15/DR/W15-DRr.parquet` | 6d2120c062b6f051 | 2198 | d … 2026-11-09; t_plus … 2026-11-10 | `wdr_walk --run wdrr` |

После открытия 11.11 08:55 новых сырых файлов в `data/fwd`, `data/iss_check`, `data/iss_ext`, `data/iss_hist`, `data/iss_lead`, `data/raw` нет: `find … -newer data/fwd/models/OPENED_HARJ_FWD_r2.json` ничего не нашёл. Календарь `data/calendar/torgovye_dni_moex.csv` заканчивается 2024-12-30, на 2026 г. не годится.

**Расписание по столбцу begin** (`sessions.py`, новый период, будни, данные до 2026-11-10):
- **SBER.**
  - Первый бар 06:50 в 179 днях и 09:50 в 3 праздничных днях. Последний бар 23:40 (179) или 18:50 (3).
  - В основной сессии всегда 53 бара (240 из 240 дней с барами 10:00…18:40).
  - Ноябрь: 02, 03, 05, 06, 09, 10 — по 102 бара; 04 — праздничный формат, 55 баров (09:50…18:50).
- **IMOEX.** Первый бар 07:00 / 09:50 / 09:00 / 10:00, последний — 19:00 / 18:50 / 23:50. В основной сессии 53 бара.

Отсюда ограничение на время записи: выпуск — после 18:50 дня d, запись — **до 06:50 ближайшего торгового дня** (начало утренней сессии t⁺). Сессии выходного дня тоже считаются: перед субботней сессией тоже нужно успеть. Безопасное правило — записывать до 23:59 дня d.

**Чем и как пополнять** (только существующий бесплатный источник — MOEX ISS candles без ключа; новых сервисов нет):
- **Образец загрузчиков** — `scripts/dannye/fwd_sber_m10.py` (SBER/TQBR) и `scripts/dannye/fwd_mkt_m10.py` (16 бумаг TQBR и IMOEX).
  - URL: `https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/<SECID>/candles.json?interval=10&from=…&till=…&start=N`, страницы по 500, пауза ≥ 0,3 с.
  - Проверки — `fwd_sber_m10_check.py`, `fwd_mkt_m10_check.py`.
- **Запускать как есть нельзя:**
  - `FROM` = 2026-02-20 и `OUT` = `data/fwd/sber_m10` / `data/fwd/mkt_m10` зашиты. Повторный запуск перепишет файлы раунда Ж-248, а их sha закреплены в `FREEZE_v2.json`, замке r2 и `W15/DR/CARD.md`.
  - Правило полноты дня — «день < сегодняшней даты». Значит, бары дня d придут только после полуночи.
- **Нужен загрузчик нового раунда.** Тот же код запроса и проверок. Требования:
  - новый каталог (например `data/fwd2/`);
  - `from` = 2026-11-03 — перекрытие с fwd 03…10.11 для побарной сверки;
  - дозапись по дням: файл дня d неизменяем, sha дня — в манифест;
  - правило «основная сессия d завершена» (бар 18:40 есть, сейчас ≥ 18:50 + задержка) вместо «d < сегодня».
- **Время** по манифестам 11.11:
  - SBER: 45 страниц за 33 с (00:06:40–00:07:13);
  - 17 инструментов: 6 мин 28 с (00:27:09–00:33:37), примерно по 45 страниц;
  - догрузка 2026-11-03…2026-11-20 — примерно 2–3 страницы на инструмент, менее 1 мин (оценка);
  - ежедневная дозагрузка — 18 запросов, порядка 10–20 с (оценка).

## 3. Ответ

### 3.а Первая дата цели t⁺, для которой прогноз можно честно сохранить до начала её сессии

**Первая честная дата цели t⁺: 2026-11-30**

Это пн. Выпуск d = 2026-11-27 (пт) после 18:50 + задержка ISS. Запись с меткой `date` и sha входов и кода — до 23:59 2026-11-27. Это план и оценка. Почему именно эта дата:

1. **Раньше нельзя.**
   - Сейчас 20.11 17:0x (пт). Сессия 20.11 идёт, поэтому цели t⁺ ≤ 2026-11-20 уже начались или прошли.
   - Ближайшая мыслимая цель — t⁺ 2026-11-23 (пн). Для неё вся цепочка Z0–Z18 должна выпустить d = 2026-11-20 до 23.11 06:50. Это значит: новый загрузчик и кадры, тесты, независимая сверка, заморозка раунда и критерии Ж-301 п. 4 (статистик) — всё за выходные. Не реально.
2. **Объём работы до первого выпуска — около 4–5 рабочих дней (оценка, разд. 5).** Начало — пн 23.11. Готовность к выпуску вечером пт 27.11 — оценка p50; p90 — выпуск d = 2026-12-04, цель t⁺ = 2026-12-07.
3. **Первая цель — понедельник, поэтому есть запас.** Если выпуск d = 27.11 не записан до 23:59, его можно записать до начала любой сессии 28–29.11 или до 30.11 06:50 (❓ 3: есть ли сессии выходного дня 28–29.11). Только после этого 30.11 перестаёт быть честной целью.
4. **Правило для любой будущей цели.** Прогноз пары (d, t⁺) честный, если выполнены все условия:
   - входы обрезаны по d 18:40 (`limit_of`);
   - запись (DRe, DRr, W9 и sha входов и кода) сделана до начала ближайшей торговой сессии любого формата после d;
   - процедура равна замороженной в разд. 4, а продление на 2198 архивных парах воспроизводит сохранённые ряды побитно (или с допуском 1e-12 для torch, XGBoost, LightGBM — как в Ж-248).

   Если первый выпуск сдвинется, первой честной целью станет следующая торговая сессия после реально записанного первого выпуска.
5. **Возможное отступление.** Первые две цели (30.11, 01.12) выпускаются на ноябрьских параметрах, сохранённых в рядах. С 01.12 (выпуск d = 01.12 для t⁺ = 02.12) — первая плановая переоценка нового раунда. Если к 27.11 готов только дневной путь без переоценки, выпуск 27.11 и 30.11 честен. Но выпуск 01.12 потребует переоценки — она должна быть готова к вечеру 01.12.

### 3.б Недостающие входы и даты

| вход | есть до | нужен с | для чего |
|---|---|---|---|
| бары SBER M10 (TQBR) | 2026-11-10 23:40 | сессия 2026-11-11 и далее; для первого выпуска — по 2026-11-27 | x_d (wdr), склады K, W1-A, V7, цель RV пула |
| бары 16 бумаг пула (TQBR) и IMOEX M10 | 2026-11-10 23:40 / 23:50 | 2026-11-11 и далее | рыночный блок K2/K3, фактор C, календарь (правило IMOEX) |
| K1 σ² (target_date = d) | 2026-11-10 | target 2026-11-11 и далее | склад K (z₁), Z cfg8 |
| K2, K3 σ² | t⁺ 2026-11-10 | d 2026-11-10 и далее | M, Z cfg8 |
| склад V7, X_w5, z 2026, e_d, s_d | на диске 2026-02-27; в бегуне открытия — по 2026-11-10 | 2026-11-11 и далее (пересчёт бегуном) | cfg8, X1 |
| cfg8, X1 (π, s, M) | d 2026-11-09 | d 2026-11-10 и далее | S-RCK, W1-A, потеря R |
| W5-G β, gap^PIT | d 2026-11-09; строки календаря PIT до 2026-11-08 | d 2026-11-10 и далее; строки календаря на декабрь 2026 и январь 2027 с временем объявления (❓ 3) | β·g, слои |
| C_sessions, CM feat | 2026-11-10 | 2026-11-11 и далее | 𝓜_K S-RCK и W1-A |
| S-RCK (rck: C, кадр, RV) | d 2026-11-09 | d 2026-11-10 и далее; кадр пар с RV t⁺ — после каждой сессии | кадр DR и W9, пул, C для маски W1-A |
| wa_state (L^kind_Y) | 2026-11-10 | 2026-11-11 и далее; **θ^2027 — с первой переоценки 2027 г.** | признак W1-A |
| W1-A1 F_A | d 2026-11-09 | d 2026-11-10 и далее | опора W8-U1 и W9 |
| wk_store (склад K) | 2026-11-10 | 2026-11-11 и далее | x W8-U1 / W9 |
| W8-U1 b̂ | ноябрь 2026 (переоценка 11-02) | декабрь 2026: переоценка 2026-12-01 | W9 |
| W9-U1n | d 2026-11-09 | d 2026-11-10 и далее | опора DR |
| wdr_store (D, E_перест) | 2026-11-10 | 2026-11-11 и далее | x DRe, DRr |
| энкодер TCN-w5 **2027**, И2 **2027** K2/K3, θ^**2027** W1-A | нет | первая переоценка 2027 г. (первая торговая сессия января 2027, ❓ 3) | cfg8, K2/K3, W1-A по архивному расписанию — решение класса A (❓ 1) |

### 3.в Ретроспективные даты после 10.11.2026

- **Ретроспективные цели t⁺** (13 торговых дней) — их прогноз впервые будет собран, когда RV уже известна:
  - 2026-11-11, 2026-11-12, 2026-11-13;
  - 2026-11-16, 2026-11-17, 2026-11-18, 2026-11-19, 2026-11-20;
  - 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-26, 2026-11-27.
- Им соответствуют пары с d от 2026-11-10 до 2026-11-26.
- Праздничных будней в этом окне нет. Строк `weekday_closed` после 2026-11-04 в календаре PIT нет. Правило IMOEX проверяется после загрузки.
- Эти пары считаются тем же замороженным путём после записи заморозки нового раунда. В ряд они идут с пометкой `retro = true`. В перспективный критерий Ж-301 п. 4 не входят. В пул переоценки 2026-12-01 входят как закрытое прошлое.
- Если первый выпуск сдвинется, ретроспективными станут и цели до новой первой честной даты.

### 3.г Какие звенья требуют расчёта вперёд архивных моделей и есть ли штатный выпуск

| звено | что считать вперёд | штатный путь | что мешает запуску как есть |
|---|---|---|---|
| K1 | ежедневный МНК | `fwd_k1` — да | раунд Ж-248 закрыт замком; `fwd_src` зашит на 2026-11-10 и пути fwd |
| K2, K3 | ежедневное переобучение, И2 2026 | `fwd_k23` — да, до 2026-12-31 | то же; `build_cal(LAST_SESSION)`; И2 2027 нет |
| склад V7, z 2026, e_d, s_d | дневной пересчёт | `fwd_store`, `fwd_z` — да, до 2026-12-31 | то же; энкодера 2027 нет |
| cfg8 | помесячная переоценка (2026-12-01), дневной выход | `fwd_cfg8` — да | то же |
| X1 | π каждый день, α помесячно | `fwd_x1` — да | то же |
| W5-G | β помесячно, gap^PIT каждый день | **нет** (`x1_w5_gap.walk` — импортом) | окно M `x1_w3_core.load` собирается из файлов раунда Ж-248 (2198 пар); календарь PIT до 2026-11-08 |
| C, CM | дневной пересчёт (PIT) | **нет** (`c_data`, `cm_feat.build(cut)`) | `Src` зашит; sha `C_sessions` в `cm_feat` |
| S-RCK | помесячная переоценка R и слои | **нет** (`r_walk.walk_variant` — импортом) | `make_ctx` читает окно M и сохранённые ряды фиксированной длины |
| W1-A (склад, W1-A1) | дневной склад; помесячная переоценка R; θ^2027 | **нет** (`wa_data.build`, `wa_walk.walk` — импортом) | `YEARS` до 2026; сверки sha и длины |
| склад K | дневной пересчёт | **нет** (`wk_data.build_cut`) | `Src` зашит |
| W8-U1 | помесячный гребень | **нет** (`wu_walk.walk` — импортом) | `load` требует sha rck, W1-A1, W6-Q2 и длину кадра = 2198 |
| W9-U1n | помесячная нормировка поверх b̂ W8-U1 | **нет** (`wx_walk.walk(…, src)` — импортом) | `params_saved` читает сохранённый W8-U1 с sha |
| склад wdr-1 | дневной пересчёт | **нет** (`wdr_data.build_cut`) | `STORE_SHA` зашит на 3124 сессии |
| DRe, DRr | помесячная переоценка θ̂ | **нет** (`wdr_walk.walk(D, var, pool)` — импортом, без правки) | `frame()` сверяет sha rck, W9, склада и списков дат |

**Вывод.** Самостоятельные архивные модели K1, K2, K3 читаются через их штатный алгоритм и расписание (Ж-247 п. 6, Ж-248). Нового подбора нет. Нужен только новый раунд бегуна.

Звенья W5-G, S-RCK, W1-A, W8-U1, W9-U1n и DR — внутренние компоненты гибрида. У них штатного выпуска нет. Для каждого нужен новый загрузчик продлённого кадра, который вызывает замороженную помесячную процедуру импортом. Обязательная сверка: на 2198 архивных парах продление равно сохранённому ряду побитно.

## 4. Заморозка процедуры выпуска DRe: замыкание импортов и артефакты (текущие sha, без записи FREEZE)

**Корни замыкания.** `wdr_data`, `wdr_walk`, `wx_walk`, `wu_walk`, `wk_data`, `wk_walk`, `wa_data`, `wa_walk`, `r_walk`, `cm_feat`, `c_run`, `x1_w5_gap`, `fwd_cal`, `fwd_k1`, `fwd_k23`, `fwd_store`, `fwd_z`, `fwd_cfg8`, `fwd_x1`, `scripts/fwd/otkrytie_raschet.py`.
- В замыкание входят все `import`, в том числе внутри функций.
- Скрипт: `python3 …/dref/closure.py`, rc 0, **296 файлов**.

**Сверка с заморозками** (`frz_cmp.py`):
- `W15/DR/FREEZE.json`: общих файлов 57, sha ≠ 0.
- `harj_fwd/FREEZE_v2.json`: общих файлов 134, sha ≠ 0.
- **124 файла из 296 не входят ни в одну действующую заморозку** — звенья Z8–Z16 и их проверки. Новая заморозка раунда должна их покрыть.
- Новые модули нового раунда (загрузчик, источник, бегун, загрузчики кадров) появятся позже. Их sha в список не входят.

Замыкание (sha256, путь):
```
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/__init__.py
d69c6b0f74a5cfdebe9cfdc22f90c14bab5940a3fdafd22f65cf76664a6fe01c models_v2/daily.py
cf6da1f83d991bc7a77b89217c35a368bf528fb9e78c9ba42964b2d34aea32be models_v2/har.py
fddfd122415e8353b033fc7cfc35b62fc88e328dd89089d9dcfaa71f42f8d7c2 models_v2/metrics.py
c7cb16e6655cad168766f83d27d68c4cf319feba12128af0301cd5dc0ef0e89d models_v2/prov.py
b5d768cc91afd2beceb5e778f2dc7a4746f2ab83c1700f5cd365e9a33ae0f908 models_v2/run_fix.py
710496437186587246d08af75c1f4a980d4b6e9770de8f1cd45cef81828b8b97 models_v2/s10/__init__.py
f98c4ae9ba178608c0f6aa212622ea72129cd9dc796943f837d6f0e946491c9c models_v2/s10/hp_ctrl.py
88d61d290398432a0757351371c33756cedaf5c20fcaecedb450d26079b6c8e6 models_v2/s10/hp_daily.py
c628f6f61e0aedb428e7318c27eaefaf9b815f0204df99ccfceedd2494175cb3 models_v2/s10/hp_engine.py
d510310cf48a27836b50a8810feea74403c1fd22bb2ef7919acbfb8f8816713b models_v2/s10/hp_feat.py
c8136b0d71fe0fe7c1c58628bd8618f7938e1cf7c376c0926e17e80eadfce11f models_v2/s10/hp_har.py
e32bafde3440ea9dd88ac91821d4c6e813fdd0565e8ebcec635c7c78789c1d7a models_v2/s10/hp_hyb_out.py
a75ec4eec11ce2fa5ba03bb5c2a37facfa33540baf789f06b5b840cae34c7307 models_v2/s10/hp_k23_calc.py
2f177dfd2da2fe574f73cad678ccb9f1af064ac11fa725e2e65e484fa74d3471 models_v2/s10/hp_k23_world.py
9194d3277aef576e73352a395cef84ed5d2429970464ef10e7f70cffac9b0b6b models_v2/s10/hp_panel.py
423f2313d4b90a68eacc6c7119bb03e5da23fc4bb4e166e1a98ea013a18bfbc9 models_v2/s10/hp_paths.py
ba21fcb24c2b373f161de88e013cc955918ec2eb5e5dd5b87f60775469af3762 models_v2/s10/hp_stats_cmp.py
7441fc5a855604a0c098e765de6c3112ccc6411ca7a04bc31c6aa2b2ea91a7c7 models_v2/s10/hp_stats_sel.py
56bd1ee8500ec0eae0c3effcebc235a9e306fed51a4048d0d536d3cb78136d33 models_v2/s10/hp_stats_tst.py
f68adb09ccee16d0666f087c88d313dd48be2b9ff99d40b0e43e7e71fafb6b42 models_v2/s10/hp_sync.py
65862ffdacd9bfe7c6a17cd4166f8be0b033a04a88cab832bdd06405400165eb models_v2/s11/__init__.py
e5d8f2ca01064446fa96a77587fc7a0e0efcbe2b6cc09bfdace9a7b3dea963d9 models_v2/s11/v4_b_stats.py
dc21d6aee98c67336626a579353760bbe4795d87cd0626970e76cde99cca902b models_v2/s11/v4_cld_brk.py
3a96894bcc54c1efb993013227a186fcec55e30513431451749e1412581b5ede models_v2/s11/v4_io.py
d8cd710655a573f7a3b7e819f9589d9991241a9420db3eb5b0bc651c176ca40b models_v2/s11/v4_ntp_state.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s13/__init__.py
5b3e0ee42df7b059f5843aa1017c721ef39b1ec10304945dfacd280698d41541 models_v2/s13/v6_0_q.py
09f29173f3fd77d8dcd7f758e8eb4259c71b258a55d7a583494a02d8f6b9dd29 models_v2/s13/v6_1_eval.py
736476145e6ccc67f749f26528d38cce502922b0c752227b52929f162721ade0 models_v2/s13/v6_1_fit.py
8ed79464d88b3f2ceae415d0ea80f829fc7ad0a25707c50fff2abda0a5e5b08e models_v2/s13/v6_1_wf.py
644224f4619ef774d13540a62836641cc1304d1fc0016e7c1864a6d428b1d73d models_v2/s14/__init__.py
18cad6a2935af56c8aa24dc8e04974239bfb612b728c41f69ea20c190869cc12 models_v2/s14/run_v7.py
5ce2ac8f9cd0d94d3c827e2742566383121fd04dcd9eaf82baf7ddd186c9fbfb models_v2/s14/v7_0_audit.py
1df1b861d4622b6d179b802fcefe34d79fc137f921b65e3b7a34059a85f398da models_v2/s14/v7_0_ctrl.py
e895e09d14e42495fe94b64a2ddf5d37bbf78ebb8c680b5966fcc2f134bd9bd1 models_v2/s14/v7_0_io.py
ccf3032f5e6206993bae168efec4a633d58dcae947a42327276c04333822df9d models_v2/s14/v7_0_pass.py
a1ede40af926879852528d23149d20252de0d06c6e542f08b11476cb92c69929 models_v2/s14/v7_0_reuse.py
717b6398df475c48f4a81213a28bf365f49d421bbe9df705eb4bc68073f15dc1 models_v2/s14/v7_0_samples.py
d8db1e419b375048a00f94d90e2199a7cc4a1f31415e57428de4c9d5f58d920e models_v2/s14/v7_0_seq.py
f054abf2b0406a80c814d6049463f975fee737524d6ef6722af2ea1347f7e453 models_v2/s14/v7_1b_cfg.py
52df20fb499bb48e66212f37f8a48ca5dc0342729c6a11164cc9349579c9580a models_v2/s14/v7_1b_cfg3.py
9c907979936f5390532e3747c86dd09dccf523e723d83aaa0cb4dbf7e59349cd models_v2/s14/v7_1b_cfgrun.py
3fa8da2c3c2f61ce87b24dbac9141f455aa16854e8e8724fcefd1afb1040394a models_v2/s14/v7_1b_e0.py
3279f97359a88472fa3f515c76210a9a5b2247bf386a7bab32fe2abe077d546a models_v2/s14/v7_1b_ev.py
cfedb6b4dd0786a6ddf4cb8e4ad659c8313078a863cd81b4acfc6eb48528126b models_v2/s14/v7_1b_evrep.py
4b42784dd435a1902a821960ea1347156424e9b5ee7c97afd6be5782a028cc04 models_v2/s14/v7_1b_evrun.py
71dae6fd4f2ef26df7a6887b7b1cc7b52eeb06eee28bd0343027bd8a879e50dc models_v2/s14/v7_1b_sta.py
e7a722aa612ef2f5199c4db381c47002c4e8d8dae15beb72d8d68eaddf9cbc81 models_v2/s14/v7_1b_stage.py
91dcce02282b96924e62d5d2368167e1f755b4da5f1636b906311cd46beda727 models_v2/s14/v7_1e_e0.py
7655f9baa0c0628c5aaae3f817af03c811f16cb64a82b65f3454e0923f2c87da models_v2/s14/v7_1e_net.py
dbc18fa5bb1b835ebc0c96ba3ffb750136b8bd41684af7f5fc33a13469496b3c models_v2/s14/v7_1e_pre.py
de3d660dc47fb8351a9d4b98fd2866ddf77ffaf41664c53916dc120db26f748c models_v2/s14/v7_1e_rep.py
ed2671a9869fd1d3aacef589e289f783b9f183af335962a95133b9dc01e2bd5c models_v2/s14/v7_1m_data.py
92a80f29849175aaa6f4b59600b27456078079cea3c0f7141966bfb8216449a7 models_v2/s14/v7_1m_feat.py
54b7e4c910773ae16b85ed9a3b8d8ce5973eb22e8cf30c8a9e9a138ef772b5e1 models_v2/s14/v7_1m_fit.py
800b022dbe9c068475e3422486dfc8631451f69da7a43b548aba2453ff0537fe models_v2/s14/v7_1m_forms.py
b7450eee8df6197d7189ac4ca08d6609d38cb503c77e973c75148fd3c32a3954 models_v2/s14/v7_1m_joint.py
27f5aaa27b1dd17050dc070f8165e777a2c126808b90f83a26368ace36890f2f models_v2/s14/v7_1m_loss.py
babd43e0f01cbf813daf801ef3e3782e6e64fafcf0135a79666e9cf7a5278bcd models_v2/s14/v7_1m_reg.py
d8732824da6f859679c2d8bb9a06dfc342a1e892199d07931d63c4450305736b models_v2/s14/v7_1m_stage.py
1107494ef4c75760f334d503e39e96de6d2c36f106f8b4efb5a655bf96b400e4 models_v2/s14/v7_1m_stat.py
269f8216e342666c44e97391ee82f6ad99d1b3a2bc264ee4247f0e05dfa4c9e0 models_v2/s14/v7_1m_wf.py
0dc583459986d60235b561b70bd797b94ed3b0355a23626b2715a69ffd773b79 models_v2/s14/v7_2_cfg.py
2523ca4dc7258a582709ba3311be8dd9af3f1968095c8642ec725fa7bc3bd358 models_v2/s14/v7_2_ev.py
39a98c7a90678057b7fac160e00d93adf9f1440ff1de299af7e804bae5b20be1 models_v2/s14/v7_2_evrep.py
82c9d4e7a86110d696794dd97e1c9d9e613033e8d44adffb7661b348c4db31f5 models_v2/s14/v7_2_evrun.py
dfb8e0099565a0e40c0a1f211075822f2484924c6cf31ad6dffe55568d008e20 models_v2/s14/v7_2_evspec.py
4b2266b6f87bfca94cc16f3ccb7c92f327b989e4d03e5410ab837ebb3706264c models_v2/s14/v7_2_run.py
55dd439be87d6f7a0bdcb4a0755adef3792ffecc526ef4c425ce36ea2fad8d21 models_v2/s14/v7_3_cfg.py
6acbf30d45767e2cf673391744ebcd77707787a6ec06dd1864b3ea6f0b2eab70 models_v2/s14/v7_3_ev.py
b00e0bb6ae18108152340f5bcadf21350888c89b2613e29598bcd74850139c96 models_v2/s14/v7_3_evrep.py
767c5172dd4c2255526dbb77a9bea760d175f00aa936f1bbc1e815f4dcd52b8f models_v2/s14/v7_3_evrun.py
6bbdde5df8711178d56247141d5f8744a4f2e35d0ffb40b3def30b10e83ca12f models_v2/s14/v7_3_run.py
fbf0bbb6b5dce7fac1a17291995a1236069024ef0dc5427ee6a1fd8c1e6a5f93 models_v2/s14/v7_4_cfg.py
feeaafdd768a045eb0c6fb125c658dcba834e8b73aac5c23bae2fb810b4163e3 models_v2/s14/v7_4_chk.py
3722fde6a296d347ac89575e95d6ad30b9e4edccd0e75d24588c6447388f4d91 models_v2/s14/v7_4_dx.py
171b6d3417a4f294af5d62dd2b25788f9b29954ea14f55a18a7d92faafba3ebf models_v2/s14/v7_4_ev.py
8918088633331f0a5f5eda33e6b7688c456a6caa5437fef6e8430b2d924a8c2f models_v2/s14/v7_4_evrep.py
4c2905e8d888e5a4d1d34b6d89bd3af935aa7f93a241cc733264aefa5159dd9b models_v2/s14/v7_4_evrun.py
23a9ff49ee9c7f93f1e9316c59b389276ecc115c29eb1e8f9088f585eab276d8 models_v2/s14/v7_4_run.py
7b87e2e8d5be096d5fa9a9bf0ff262e130ef78447cc34ebac79f972f92d65c01 models_v2/s14/v7_dx_core.py
b8867c9ca5cc1dcda8890112facff459ac73b481083e9410b225f62427a07861 models_v2/s14/v7_dx_dup.py
b528e13f81aee2beae2dee6629a963681507017caa6ba1823a2dd8b0ca8e8ed4 models_v2/s14/v7_dx_enc.py
607a80275797dd299c1c52cf316cddc0049dbd114efefbd5713b2d334ad061fd models_v2/s14/v7_dx_reg.py
5d293a17b2f8f3073ca22fca1688dd73cf38b390aaf2a3f1c273cab325291a1a models_v2/s14/v7_dx_rep.py
c6702c31e6137f6139c3f1736f122158a834cee09cb64ab51d65cb96f3477b5c models_v2/s14/v7_dx_run.py
1fbad76214326c5ff2a5376ce71b1f46d2ea5044fe2cf497e1198cc79071ef2b models_v2/s14/v7_dx_sig.py
de3084576b6da1c3df1dcc3991c7c312c1d6b0fd26dbd61522e62f6f0b0f0863 models_v2/s14/v7_fin_asm.py
b6fe87371640b35d8b77854095926b579b9bcf758a5474b084cb83c418b29eee models_v2/s14/v7_fin_check.py
95f8ae9c76e774c5fbcfd4b6218eb6673d39b5d4eec76ea4fb74d2c017e83157 models_v2/s14/v7_fin_data.py
cf8a803ebc9f75394ae5e0fe4c6871d0e2b673a80cbc0399601e753e33a99da2 models_v2/s14/v7_fin_doc.py
acdee4f1b6e68dceaa162e11a8f6133c7a7648ecd6726342b13d58f155cd85f9 models_v2/s14/v7_fin_doc2.py
d56e60e97316dfd71ad76f11c0ab6273f218d7e8f8e74087d054cf597c030e40 models_v2/s14/v7_fin_docheck.py
3da77eaf3826683e5cfdd79fd14e9548222227ac5c805d8a91e0a2f4b28b1f52 models_v2/s14/v7_fin_stage.py
70320586967cbba0285bc4dfbf4b786d33f6a73e70e0831d09ef1fe5b076dbe5 models_v2/s14/v7_fin_tabs.py
83faee1983366599da4d47bdf631e3c84836a10afe83d6c7d37b6a696b8b3e28 models_v2/s14/v7_fin_text.py
9d03a6085ecc90a16c44c42174f6001a2b9a1427209ab04cc12108c3bf6c884d models_v2/s14/v7_fx_arch.py
ef1bc955d3961b33b229ca7ebee837dc7315f344b97959ecc2c350d47d1fb330 models_v2/s14/v7_fx_warm.py
79c00e606e43249e5de662efa2c934a0af7a6e8d6ad446203227b5534fd3008b models_v2/s15/__init__.py
d68b6163556eaec784e8ce27c1f1a0a615b85ebe73a9bcd4de60b2b3eb736423 models_v2/s15/de0_core.py
144a9ec48cab6d7153b1ad95af665fe5c4613bd11f252fa900a77819282a46a6 models_v2/s15/de0_data.py
f50a5c464a2901cbb0f38332a97560f986aacc24f7acc88ae9234e87b62a0834 models_v2/s15/de0_groups.py
6fe53e998643a5f54a3137b6c5b2f56946db29666412e21392690abc0b58ea62 models_v2/s15/de0_io.py
62f2cb540ca98e4432eb4c9fcd95b6e9e66736e9341b6bc5b2a899e583298aa2 models_v2/s15/de_e1_state.py
76d3da715e6550c88c8c6f19dd4f0e4abb2c0ae06ded466f682c9efa1827dac0 models_v2/s16/__init__.py
88584a69d6446764dc1f827ccac96e1c2c2a32eb7f470ee9710562b987dd2679 models_v2/s16/x1_reg.py
6171ab09df8e26c79901d9f19557be4e3ff29c4d4b3c867912abc5161a65c986 models_v2/s16/x1_t0.py
9ed8a56b6a11e7d3c28f244232baf86f5ffbaecd3020d6edaa78a94277c059ae models_v2/s16/x1_t0_doc.py
789aa17fd15389bc882f4b7c676d78e481a5bc19bfbdc156a054988eff255806 models_v2/s16/x1_w1.py
366b0bb339ffa1212911179e5f5822619f493bb930063b000601c48ca831f819 models_v2/s16/x1_w1_doc.py
4ced3357eab2054041f8ca932678aeb64ec205dfd6b7d470c8341dca701a01a3 models_v2/s16/x1_w1_join.py
7885ab8e3c0ea48783f346f7399a2b4f892f5f703831a7543837b69cb44a9b53 models_v2/s16/x1_w1_st.py
b59b24235c87cf76d32aa89f04d9be684866a8435ae81988cbcfa8482c198e9e models_v2/s16/x1_w1_stat.py
44b80cc5a13c7cbcb31f5bdc8e69181f7f5a5c6813b6ba8561bb4d264ce5b96b models_v2/s16/x1_w3_core.py
ed27a2b150168de971542b0c2e2a1f6bdaddefa83fe5b84d1d80b354afefa39c models_v2/s16/x1_w5_eval.py
85f3506a7719fd9c22121f38851d630137942457f63880af3560e6773dc6fa96 models_v2/s16/x1_w5_eval_t.py
1e3bafdb0e0354f23137931f7cfaab9c8edd0c9c3e44218f2e5a7e332765827b models_v2/s16/x1_w5_gap.py
5713b986f191adb13c08c056facfcc6e8e34b32684b9c5d52be8a59ef063fd51 models_v2/s16/x1_w5_gap_cal.py
48724e1dfc4d560e60ebf6b28ad989fa88852f5a09341c0abe2b2f49e9b5102d models_v2/s16/x1_w5_gaps.py
b53744a2463731788914bb0ba6713b4d6d769105d0e3180a6d30866ceeae0972 models_v2/s16/x1_w5_reg.py
c889e94d8fb03d3af0cba038b1dae9fdcadc7d6d312940b6d4e188629bce3d11 models_v2/s16/x1_w8_diag_core.py
606a75ab671f447ddc444018d9b8a5c326d4fa66164693f7febf37be06210e9d models_v2/s16/x1_ya_eval.py
7f52a9236c35ca5220b9e73deac907978bfb39a519288afe7cbe2598cf5911d4 models_v2/s16/x1_ya_feat.py
07690af6b2ef6dd965f001c790bbfef3750158dba62bdc1c02428d021078497b models_v2/s16/x1_ya_fit.py
3d9f87b51272d7120610f198264f57e643dcbd77dd1076476fbe7b4422807447 models_v2/s16/x1_ya_walk.py
66c3286fd9afc62f26c06d7c814044dece52ca8e327194282aaf695c4db4a393 models_v2/s16/x1_yb_feat.py
160d883651a30a2dfff96230fd0ac9e4cc921b71a1cc8b14782eecfba9556840 models_v2/s16/x1_z_crit.py
8f6897f5a827e05ac6520c8bf17a8621ee08f91d6cd601dfd2cf2344228adf56 models_v2/s16/x1_z_eval.py
6f86ef51eee89c2a6b1623518d9a0f7cb1c5e949460918e62ffac768e1e69d17 models_v2/s16/x1_z_feat.py
eaa1741edb89746e63a4a7cf397fbfd03a61a6657e1c52a3c9377ba0433357e7 models_v2/s16/x1_z_fit.py
69e9c06191bd5e300e285d154c932113c4f4f7c66e18077d6f2a8c8c0a91612b models_v2/s16/x1_z_walk.py
900c4945d13ccfac4531ddbf42d5647545815091cde280e70975269b4da95a47 models_v2/s16/x1_ze_crit.py
0e0a2d8c66be3df4a79531f4825f2a8d7154a3f36c7bb41e291000ab81a512a8 models_v2/s17/__init__.py
fb512250bf65521bd5f246ae6d0898dae98fb48464837f2ed207399f4f7a112d models_v2/s17/fwd_cal.py
f8375bfead3911ff73598d9ce34427822c129a1a7212fbf205cb55ec4128137d models_v2/s17/fwd_cfg8.py
85405e915395104db91a3e08dfbe22826323491f4cfce49e2984b8837d9e3d8e models_v2/s17/fwd_eval.py
cc59081dde372c18fee7ae71d5391a407180af096f46dd64d5842b77e2c55a32 models_v2/s17/fwd_k1.py
e4fa3541820f7c1328111c07ddce8079ed25a938d76f5c510faf5830ec2955ff models_v2/s17/fwd_k23.py
b577f68a2f7b9f5045a95eec67cf1742eb10fd7150cc66972860decfa71cb916 models_v2/s17/fwd_src.py
c6e0deb859dc03d9e0879dea5dd0fb4057869bee752e0809071dfda2ad0e6809 models_v2/s17/fwd_store.py
7989ea2be00e5c9dd1d348ca587731cd3545a1dc85c326f393fc799074bdfbdb models_v2/s17/fwd_x1.py
d4dfb8e7fac5084e29f0e1f4e87e10c608764abedbd46a549f77412485c0bbb8 models_v2/s17/fwd_z.py
55b8478a002b228ddcad1a75a0cea9dd30c26bbef31e420d131e59c45e8122d4 models_v2/s17/fwd_zb.py
75bbec10522bbdf32a465f4a931a3bbc083004863029e63f8cb8724e811569ec models_v2/s18/__init__.py
9a856f1db1fc5a57bca19c8a49b346afeb23385019713a7ee8041c853432b3dd models_v2/s18/a_eval.py
5b75d3514b92a4b8d7f4e3f649a53d6970f1023d91a4d1813f24a64f7d4d7b5d models_v2/s18/a_eval_chk.py
891dcdc5200abedf63c69588216aee3c96ef71836d840ef7f6fe9e550c52b64f models_v2/s18/a_eval_par.py
b941131469704d0cca6ec33f6ca8e3e583135655f06b83e1907d7cd2d6016652 models_v2/s18/a_eval_spa.py
74fb64773aafeb271784dfafd127176e665f1e8c605b6fed3b18f818413f6f5f models_v2/s18/a_eval_stat.py
625f701bf795780378b6ab5a52f15c89748192d052896bbfe5b74e571d3ecbdb models_v2/s18/a_eval_tab.py
ab886f396bbe080075f0726ecd1dd3a76c08982cd16e6cc747a19b451600f471 models_v2/s18/a_eval_yr.py
4ea866e6d691c7c873d63b7fca9f3c233218ccb72a9f26e0757b1a1bd3419e12 models_v2/s18/a_feat.py
dcc196384f1a607a58ad55da89366f8ca06da7db5420af30b75bad986030d4fe models_v2/s18/a_feat_chk.py
fbaf8f18f6e57e4559c0067e11e85462edf66962bc3dc1aaff295307f9f65602 models_v2/s18/a_layers.py
36d9003cf999b05dbb1536aca91356706931f396dca7a220d2b9c437f2413e77 models_v2/s18/a_model.py
252d3fb99b738d7849a311c2c6cb23a9480831175a239171b4d026c8d850fe60 models_v2/s18/a_model_chk.py
417f3c3cc2c8f7f1b9ab13231d75d1c52474e2a425ee49c1b7ca5901364f05f6 models_v2/s18/a_reg.py
2535a2950ec28a65df2498083cd6718acff02b2d3c0a04de4c7efd7279eede1b models_v2/s18/a_walk.py
6d84a0f1b777000d4a10636e3bd165770106943b29aff37ca1a524b74deb93fc models_v2/s18/a_walk_chk.py
bf8e49e0fb3addcd57f4e83fd592e054ca63d7edc6be5d6e8d5a50ad14ed30b7 models_v2/s18/c_data.py
1a711761edbb2c558eaab219e552ca29f6b1abd41c2fc4df5fada803b5d73431 models_v2/s18/c_decomp.py
afdbb021b2dd08ea4bee04980e5989be2299ceedaec3110f9fa63fe5d7e54528 models_v2/s18/c_factor.py
d181308e83d5b2d6df0f5cd31e827df16e05f8f5e685b68ae312118cc39b3233 models_v2/s18/c_run.py
796d6c7277b964097b4093e0b28f84ff0ba9cc384bfcf207a43655147fadc7e3 models_v2/s18/c_sync.py
cf2ff18747cbcafdbebd94d0f4f8b4d07973d2963baa935d7d7c44f1bb2e68c0 models_v2/s18/cm_eval.py
e4658720902c9dfc9a43f12c72d98bf9991d94808e381ec612d060efc522348b models_v2/s18/cm_eval_chk.py
6008e770f946998d88b408b65c6212d1dada9208ccdd2d0817f235756fa50d79 models_v2/s18/cm_eval_par.py
c0bd38bc15e8cb533e68215003eb4c33c46d314e6e48e29d450e8d2151d67fe8 models_v2/s18/cm_eval_tab.py
3581142138a34b077df27086b5735820d6a273c23d9c70691a21333ea0e6065f models_v2/s18/cm_eval_yr.py
093be85e40a9cd68fc340afd5009873f36939670b89baefd1264c9ef0d2338f9 models_v2/s18/cm_feat.py
623401b95fc01aa464796f8e7f46986a1c1c91804f6b749a81e3879d5e110915 models_v2/s18/cm_feat_chk.py
1d8e0b7e498eeb1052be243e1e9e4ab2070307a3b7e5bfdec825d6f9b57e2663 models_v2/s18/cm_layers.py
a3f8d71d553e4aeb0a1d02ee05403949e30d8d8c3d8e57e6b6d5eb6e71c8debd models_v2/s18/cm_model.py
ed137d405a8363a75503fb4c21e4d5f25274fd8417eb5cc6afdc575704d6c138 models_v2/s18/cm_model_chk.py
633ce6dbb764ff1dbc4a84f6a00a61b37999cc67d6500f59cfba9ccf62c28842 models_v2/s18/cm_reg.py
96d0a3bf002cbc01571a23e7ee0edf123b14c3161f074b375f22e837e3df1419 models_v2/s18/cm_walk.py
783d6c83b38cf077d18db3a0ab5e46d3beb659b62da8165fa0f8213742997674 models_v2/s18/cm_walk_chk.py
3ae5c9b1af7e38e4025619db5a423c1724ba3b4b31bf50191e678da6b5bd783c models_v2/s18/r_loss.py
96bca401ef83aabc74bd55cf0417613ed3e52154efef34a3e6ca9ee283730aba models_v2/s18/r_loss_chk.py
8933ffb529548156776171d8c0a892cefdd0d69fe43b4d93d5375ecbd8c6a31b models_v2/s18/r_loss_syn.py
942e1f5692fbe8056ed85920e031bcec62819352ddf82deb5f6bd8aae451d1e7 models_v2/s18/r_reg.py
9021113db1d3a0bbba1ac5e3d6526063db23bef23d45b651ab0a57cf07c362f6 models_v2/s18/r_walk.py
3dca77144214819f2fed0dadd6b4913c30659b2a021909b9b177c1c051e7a1c6 models_v2/s18/r_walk_chk.py
8262991b3bdf70f56caa0c36c453415198d6b83c81dee10ea29c932beb2674e0 models_v2/s18/r_walk_ctx.py
538447ba7b318d7d3a43ce251ffc244fdaa156a6e4f1d01c32482b2285505f25 models_v2/s18/rr_data.py
8ac4d94c74437faa8e363c55a284f24fd6971cc6d8ec70d09830ccf6c3667ffe models_v2/s18/rr_data_chk.py
abf627c8fcd85b445fdb81251d57e7527687f7333f5a8051f091dd75530117ec models_v2/s18/rr_data_pit.py
c4cbc6982ef6f176bd2bfefb301ab6f7974a438d5d5700ac79a6597989df78d6 models_v2/s18/w1_reg.py
38a1a7d572d5ed2f77634a5b878b353f5cb9902bd42e39b3a31d444c51bc184e models_v2/s18/w1_reg_dry.py
33cfaf584072c10e7df7605625ed13e5b1e3e12fa54bc76cf463af3b7c392f6d models_v2/s18/w1_reg_w2.py
028de539b16087202577d2867a9dc1538c1d2b9a4b3af3b9db7153f51e04dc1f models_v2/s18/wa_data.py
a28de4ac32f5b403300d2b6805095698c8fa8918f25f5fe218e792e437047a83 models_v2/s18/wa_filt.py
f00adc34a9926243210c5cbc2b616753f503b056baeecedd83535814bc67e852 models_v2/s18/wa_model.py
6185ebce161cc3575c03e2938d4e478c7f5a08aa9fe222be0c4d9c411aade093 models_v2/s18/wa_walk.py
287ddbe821ac62dfb564cafaa2db70159a5b4bde7fef5ec7a98d2af3665e2d45 models_v2/s18/wdr_data.py
5f7c4007988ddd16e25b3831d9ac47273a34f3c7f32e4b524e32d83ee315badb models_v2/s18/wdr_walk.py
be1342476cbe18c2a2004e5d1cb526e4652aa951e506484c4d3b9ec2278322f7 models_v2/s18/wf_data.py
6eccd01a56102e3609e561b617ece3bd79c6f4a4b031f2bed56d1e3c58181c2a models_v2/s18/wk_data.py
568de5f771317094570021f5a0091c5e348022a277622b6bbc5e8b9322689d7c models_v2/s18/wk_model.py
4f1a6ea85f57deb4224e1df81cbca0b7b08c04beaf258357d252109d10cfff8f models_v2/s18/wk_syn.py
21a66757d634e8b7050aeb23171fe3516e42cc4578b4f0ac40123be890d18daf models_v2/s18/wk_walk.py
801a23e0ddc1b01235d2a47cb610f05bc62a97d40d5dcedecbc9457d682a152a models_v2/s18/wp_model.py
522e56c82f68ee716040f33f44ed2b8749609fcd3488c71fc4ccc28d9cefcd0f models_v2/s18/wp_syn.py
4a4e4136da1e3d8049861bf9e731b307b7169969edcb0c1f13932a8fcb5a55d5 models_v2/s18/wp_walk.py
52ab52836d9e509c313a284035daab5fa16908d1c07df06e43c92b33d3cc15af models_v2/s18/wq_model.py
0b44c9bc036e611b23e5b66297e9f284087b4633cbe6991d364b333ee5b373bc models_v2/s18/wq_walk.py
b27faa9e88155e3012f7a04f53154fd26f8f25875e96090b578a3160a3d53982 models_v2/s18/ws_model.py
385b158a61f770635d63d44d07e4354e2a6755220f64fd72899de5b1f7cf63d6 models_v2/s18/ws_syn.py
8ec8073b66258b4772803d991f158c1008707c88a47737f454b001038b42cc3b models_v2/s18/ws_walk.py
8d045642c0c3122773e7eb924bebf7ee65237ce07fdd043d480016f918ed290a models_v2/s18/wu_walk.py
342e7bdcb13fd6e7d023bcba4b3db043c06a73dfd9fa4be5acf45fc31606cd49 models_v2/s18/wx_walk.py
db45fd09e836538b8f017728c6ab9ff0129f8f4c37cfc852f5126b6b257a05b4 models_v2/s18/z_feat.py
b8b37f307f0ca89ab73d455cd5126293c00542703dfe6efdca144e1f293772f1 models_v2/s18/z_feat_chk.py
95d2a4498af2ce545c24d7c5e93d5024319bf64743f983dacef7b0515bd39991 models_v2/s18/z_model.py
f8350a14b9729462b67182b4311c3ae57b45dfc48c4a6ca277edf39d426c9f5d models_v2/s18/z_model_chk.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s2/__init__.py
eb141658f0a332c625bb03f54b3b1f0a3f5f62351a4e76cd9e8698a74c764bb2 models_v2/s2/boost.py
2ccb660ec6e3cfafb4ae14c6f0c6ecf547c764e7232ca51177f09e5f56782618 models_v2/s2/features.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s3/__init__.py
9421de268dbd1d3e089cda5e9064ca79b95a5c6fbf2f834b34f2c20bad604290 models_v2/s3/dm.py
3eb420a78e69a3e527a885c0b0496ec037f5f96fb516e83f304208ac985a2f9a models_v2/s3/gen.py
29beb711437d20507ad7b10babfd730c2068076f08e46c1c518a041cb86df08b models_v2/s3/post.py
d0c18c03ded6025af40a8d6eb144d6f67935f9798599710367ece953bf946501 models_v2/s3/resid.py
a6f6fa25bdd0d7e3ce92aa202b5a1f69e905f09f16d7667f18b55bfe62454734 models_v2/s3/scale.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s4/__init__.py
9fa514bbf438835b9479702de38c56fd8f4976890ea57228487564eb0026c38f models_v2/s4/design.py
92bea4642cceb7ea4b38f92e4b423ca9539da1efaa40040d3d41837af9ff0bd4 models_v2/s4/diag.py
984ca879f4b16cc180c36d253cadec47dab1eb0395021f0e4824d54218f90143 models_v2/s4/fit.py
7938e41e92fdf06ab1653075157c0d9cbf98c580f9052125b2baca2e26e84eed models_v2/s4/mkt.py
28cc973ec56981068f26e6b7ebd69e4b9e0509c0de1747270b8900312d32a1e8 models_v2/s4/prov4.py
0fee5f7f581475f6ec1073349f185f51107b03827c92672fb306e42e78f4cf2f models_v2/s4/rows.py
13a88182e95818622b9af1344cafe2e90fddd4f1270b92cf060a2d63c982e42d models_v2/s4/runner.py
7f33e95054d01f26a9ed909e1e56e0f1c459bfa1ac0d1092441235fc5d338d92 models_v2/s4/select.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s5/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s5/b1/__init__.py
c900c50cd3ddd4d498ae11429c08d72049af895883aa2c0dd3f2b9060e6658bf models_v2/s5/b1/designs.py
4663e94034564c367cbece0d831ed9141bcbc214fbd2faf6f98a491d6d7b8150 models_v2/s5/b1/evalrows.py
1bba3eccb5138c92b0fbedd800f4c055c2f95db133e3a2889848111de1c2aee0 models_v2/s5/b1/fitobj.py
73a8069bef611d63c9d91ec73a3ae1702748911b0005f3bcd6c1a6d253ff5493 models_v2/s5/b1/jobs.py
1c1c69f74bbda6ed695dcef13d67a949076b40878e663c879f2ed25b50596a35 models_v2/s5/b1/losses.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s5/b2/__init__.py
8ac97f260196662e85849d9d2c0adcf6085c0b27fb8a1efa21f06660ecd558a7 models_v2/s5/b2/cusum.py
b4ec2cb95ad1560cbd4944c66bac7e687f89ce8850e96546e099e42cd5a37dee models_v2/s5/b2/engine.py
151713333b32f08e5c8993f3b6a8ea86c6bbd0815d83f0909935b80781b17d50 models_v2/s5/b2/feat.py
e29d5d5a9ffc93d70d3f37abe098dec9d27e56ace861b0e58d87f3dfed93114b models_v2/s5/b2/feat_day.py
e9c9927cb1b3eafd5b23494a34c5004cd68df78cbbebe91ea74a3bb1572d212c models_v2/s5/b2/loyo.py
e82f9ccdd22acece90db7c17f45fb3a8153c8c68fbd20c8b1c80550c89a90f3c models_v2/s5/b2/tab.py
d905a527eeb64fc75c46e56d1029f13a74288a3afbcce6d5b42748c2f792d364 models_v2/s5/b2/util.py
57b02a2c5d52196771697e34095130fb68e1789f7c15677ffae804b9d0f05524 models_v2/s5/b2/world.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s5/c/__init__.py
6eabfd8bb5aa5ef0b766878dbd937c031e669a1308dba85ceca3ba22959c4aa3 models_v2/s5/c/fitx.py
8be6c3b8cf00286499c4a1d475543188d60c39fc11632940079440aaadc83925 models_v2/s5/common.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s5/d/__init__.py
efea24be6b949ab2c4556d45b87e962d1101cb5cfb5aa4d77773157b0e3f0d96 models_v2/s5/d/stats_d.py
325623d3aad360f04637ae670caf3cef67dc23e86456d0241545db53a300cdef models_v2/s5/pit.py
515e534efb9a6d941fdc5c05f59c2bb04a9b77067c6fb2bbc1c1eb1a1147ff25 models_v2/s5/registry.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s6/__init__.py
82d5e975e4f52e28b47d288288592a4185df3d9a3ef2a5e5a6ada3f3021c2b06 models_v2/s6/diag.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s6/lgbm/__init__.py
58b8c11c761cf87471013cbccf989c0aa7f4abe143d7da768a00934d2d4f55e4 models_v2/s6/lgbm/c_hp.py
75761a5404f38803f2353186757af012b3dd27e18566155e275d9f77a125642f models_v2/s6/lgbm/c_l0.py
c7a3fad2ef9e69035e23523bf0173556b7a9e8501f18abe9695f59a2dc5ab6a1 models_v2/s6/lgbm/c_world.py
e947b6026e8d23feb4fac5c989812880646ade06850baba573027b64da7bca8b models_v2/s6/lgbm/cfg.py
bcada9a83d7730c1fa0f8f6cd15f0cc82d9953527d809d09baa469d10e733e45 models_v2/s6/lgbm/crit.py
add006446539dd802acfbb61f83cd800177460f7a1f1537ad0398e059388113d models_v2/s6/lgbm/fitl.py
9e9bbc42714e17f63972d86dfa15db3a7330f76df92562ea9dc849e37d4f2be6 models_v2/s6/lgbm/grid.py
3e0933ed26adc981188dd6b13cea733133b307c88832121716b94772b1a76414 models_v2/s6/lgbm/job.py
45ca6491fd2d9c045f7eae8b78a0526802a275932da0d293800f88ba6d459ee0 models_v2/s6/lgbm/st_cfgs.py
f75910ca40e59671987b05576215a57408cfd97415dd315ae688e932e109e7fc models_v2/s6/lgbm/st_lb0.py
3c5f2040c0cf6c8279902d7d57c58fbdc68563a260b63d4ad45eb9fe5bec08b7 models_v2/s6/lgbm/tab.py
fc7eaa17a065e71afd93a29e09634b231802000725816ff76429043e6b5bcdbb models_v2/s6/lgbm/world.py
f03e3e963584efdf81065af8db96f272a77f4482f1dde513cd971fd7fc98f772 models_v2/s6/paths6.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s6/xgb/__init__.py
c5229ed83f034f823898caae8f7e0637590ae18343c2f8b5b6bccdc0e966b1cf models_v2/s6/xgb/c_calc.py
cbf9d7773a2bf347f2bc7c907f3d72e4fcaf40a15f5dc1611be937cfcc0af0a3 models_v2/s6/xgb/c_fit.py
c1529b9c756952de3649ddccea9db0e26c50a4e6166f2d3d6e6f05f8a966a4ff models_v2/s6/xgb/c_space.py
44a1d0dbc3e9236ed0612d016f910385842673afd19329dbc7c9987e06d79975 models_v2/s6/xgb/cfgx.py
350bf9e0749e2bd450d6174c79104ef7733d49893bb5c25d0c983a8b0cebf296 models_v2/s6/xgb/d_comp.py
655ce3757ebad7a523a7012d428f1e5354270d9e24bacf5dbbece45cd6876539 models_v2/s6/xgb/worldx.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s8/__init__.py
7a4b1326e65752a5e7401e5aec32b84a36aaf8ecedda5681851bf4a390390097 models_v2/s8/hs_qfit.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models_v2/s9/__init__.py
1909edb0375e80f8a8782af82cb60cb5edba82546e686d40555a6b788a5a1228 models_v2/s9/hv2_a0.py
ba908736e644fce517fbeaa9fad01ef7571235fc7e79f5be5eb8f55f3ec07af6 models_v2/s9/hv2_dec.py
7d4cdb061fc82f053ecf4255de7c28400fb59c0d036223fc6908b27f1ec130ab models_v2/s9/hv2_harq.py
b413fd7af6986eff04d4b63a73d8dea6f0ae9ba187b164b542b2550e66ddaed3 models_v2/s9/hv2_harq2.py
2be51e3857420a60f9f8f09d1bce0906896676606ba87ca79279dc7d2e295370 models_v2/s9/hv2_m10.py
2b1bd77214342d5785899c41342e85a862e00ecbeb404e95cd13e45e33257d5e models_v2/s9/hv2_mkt.py
378714304b1e8688cb54b312bd690b009db13865e6d14bac892b6da43e4379a9 models_v2/s9/hv2_msfeat.py
57326e18c838e2ef73778685a4b972f0948e40cd3c8b37da84a09987a323fbda models_v2/s9/hv2_paths.py
cd6ad93adea15a4d817ec03efd1d58e1ec0c946c7e31c843632da94ecc004645 models_v2/s9/hv2_qlev.py
7f5d580099f7cac193d0120633142aa38d37f6321b1644a0cba5c24c0a7eb0f9 models_v2/s9/hv2_sched.py
f0aef28e862efdce2c9d4313f9c47bb15ea9cd4a245247609144892e6719e3ba models_v2/s9/hv2_sync.py
0d2c0d3c44c566229d0777f613cd9845505eebcbeed8b52afc95f7df18c9000e models_v2/s9/hv2_world.py
52a88b42d7fa016776275eec7733e932b64ec66860174e465c1cbb37b84e98dc scripts/fwd/otkrytie_raschet.py
```

**Артефакты и входы** (`python3 …/dref/artifacts.py`, 48 из 48 найдены; sha256 полностью):
```
ec2f73633dd01a113e8c2030784b94edba7ce8bef9a059d99f1467309388ca5e data/regen/harj_hybrid_v7/stageA/tcn_w5_2026_s0.npz
beb8cd11229f47812e2ab59dbdbc870ad1f53921446787097b2292facac80a06 data/regen/harj_hybrid_v7/stageA/tcn_w5_2026_s1.npz
c7c43289beea63b2ace1e8fe024e1f341d46ecf146b82eaf0852f23ed1099b9a data/regen/harj_hybrid_v7/stageA/tcn_w5_2026_s2.npz
d723c8cb17444a372a429f21b2688e82538f251d63f6874ca068f4b10c44aa94 data/regen/harj_hybrid_v7/stageA/tcn_w5_2026_s3.npz
d5164aa22012af4e2f6cd62ae75ae84482e087fc461824ac0a82cf188067765d data/regen/harj_hybrid_v7/stageA/tcn_w5_2026_s4.npz
d2d3c2f52041d3f1fccb0ae3918c92108ae7538fafb9ef0a0c78ef37c090c1f6 data/regen/harj_panel_hybrid/k23_meta_SBER.json
766fbc2db816dc5424f81d35b0ec06c5ffdc1c5ddcfa25716f881eb709ef34b6 docs/otchety/harj_hybrid_v7/CHECKPOINT.json
dffffef8dbbee61134c41c433bb89eb3592aed60cc22ed6fb4aec01e11bc04cf docs/otchety/harj_x1/W5_CALENDAR_PIT.csv
4092d6080c98de9de78be9c9084f6dfd0256fef78973858abb57a001a1fd3cc9 data/fwd/models/k1.parquet
c1e4b23d67eebf721694bd31baebcffe1a8735424350aae4309309794c7d8842 data/fwd/models/new/k1.parquet
61f0548e385ebeb295e19f727bab80c3d0cbbe5f36e0419dc2aeaf6857d1e20d data/fwd/models/k23.parquet
0ff9ca293639f53830de6be6edd98c20870c28f0d095c0d5d0a2a2e818df20fa data/fwd/models/new/k23.parquet
9b7062774189ad89f32805318a210ae8e28a762095e6bb21836c9f976978053b data/fwd/models/cfg8.parquet
c3a658bb8fdc7ad23707fa0f1c940ad181287bd4bdd1501edeacb40c47be8c02 data/fwd/models/new/cfg8.parquet
56d9351607780959a3e2710809f8e4871ccb44cb1f825373c8430a0a3058fea3 data/regen/harj_deep/E1/x1.parquet
12c2b3614fd2a63bdd027af98b0b9dd823217478a7d4f80a800c553a2c34e7d8 data/fwd/models/new/x1.parquet
6fc6fb60b8625f85b8bfc9b43b562a39cfb831ceeb05b501da4453aa7af7e09f data/fwd/models/calendar.parquet
7495791933f2c561407179aed6694b746a49e7f8109a47053a4dcbaf2be17c51 data/fwd/models/store.npz
6f61b4ce7487eb072a1c87d2f81ec8809ff9dec447dfa1810435cffe4f23a80e data/fwd/models/X_w5.npz
4ca82999bc8a6fb87eeff7fd03484bf7c91003e733f2aaa82a2769647fca5a0b data/fwd/models/state_es.parquet
0ae40e1bcc7691e1ea580ec52224a7f4736c629594505a8bafbd29ba80fca8fe data/regen/harj_x1/W5/w5g.parquet
c71410531eec327542453ea717c51e78ec406d7d315bf7fd8717579831d36baa data/regen/harj_struct/C/C_sessions.parquet
e31691e0d0dfff1f083d17f97f126ff0afb462d7b07db35f1c5549304b433029 data/regen/harj_struct/CM/feat.parquet
97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81 data/regen/harj_struct/R/rck.parquet
d2f65272faab975b2ef81b86c7c58cb080c65b74dfb2dc66d9c9b21e6bbb3704 data/regen/harj_struct/W1/A/state/wa_state.parquet
6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65 data/regen/harj_struct/W1/A/W1-A1.parquet
7f744becc09cf13ddad4e85908d4d66dab24bfd72fa8b2bf35fdfe112eb19e87 data/regen/harj_struct/W6/Q/W6-Q2.parquet
d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3 data/regen/harj_struct/W3/K/store/wk_store.npz
2a37fcb4e6af0bc1c0292cfc78fa6f65949a9deeb8e72750d2ffb83726e2497b data/regen/harj_struct/W8/U/W8-U1.parquet
4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313 data/regen/harj_struct/W9/X/W9-U1n.parquet
808ed3874bf299585824b4cf155909dea44346f5c21c59421c0b0d1be04dc734 data/regen/harj_struct/W15/DR/store/wdr_store.npz
dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48 data/regen/harj_struct/W15/DR/W15-DRe.parquet
6d2120c062b6f051ad27f7d5327d4de71e88de290766cae39b9c211c3d0b9f00 data/regen/harj_struct/W15/DR/W15-DRr.parquet
491b9af43f7b81e2e670cdfc28e3ca6ed57cf9389471d7cd3cc366813035c207 data/regen/harj_struct/W15/DR/W15-DR1.parquet
b451cb48473ac15c246e5d2df0dae64704dff718039e7f34ca0a05ab47d76b9f data/iss_check/bars_10m_full/SBER.parquet
d44469b4897a25c55d8c0431408d9b7a5ed5100299687c95e6172660ef503863 data/fwd/sber_m10/SBER_m10_fwd.parquet
cadc3e41cda115331db482c89b64e3cd27b0f392072114a0affb8389267be935 data/iss_check/index_10m/IMOEX.parquet
967bd294ed0c6c626415699e1f003c544322f0d7d9fb0f918feac67304f5aa5d data/fwd/mkt_m10/IMOEX_m10_fwd.parquet
1869be4539c20db27eb02a940e025250768477344f0bca642abbd0f76bacea1b data/fwd/models/OPENED_HARJ_FWD.json
a02382b8d533e5d1d7341964dfd7fe59cc19f1575cb0d8099a15c24b8fa51f6b data/fwd/models/OPENED_HARJ_FWD_r2.json
9e1065cfa98876d3a957cba95d51066b43f39e6112a034de2a39f88b8a63f603 docs/otchety/harj_fwd/FREEZE_v2.json
58c7c926d7c44bee705cae8e411a477709d11480f7b026bc9167184373d790c1 docs/otchety/harj_struct/W15/DR/FREEZE.json
d3141b21a5841c3aca29a565694978bf4f23f1f35554671a26d75252ac08cb98 docs/otchety/harj_struct/W15/DR/ADMIT.json
b17a46b3adf6c8c9081768954bb35b72798b0cdb724b8ee8a0d3b1a569d35de7 scripts/dannye/fwd_sber_m10.py
7b2b092676be8c4dcfbc758a76d806fe53133bd16c1cd191398b9e926324122f scripts/dannye/fwd_mkt_m10.py
32e03eb13363841388550fbdf61c0412962a14c8689e650ac4a73e3e7a2e650b scripts/dannye/fwd_sber_m10_check.py
3f5533d8840f85c30b497dcd42515dcd0931170cf2b82d31d99e9abd5eebe3a4 scripts/dannye/fwd_mkt_m10_check.py
e2caaa0d0e3274793d29fc8b51a3f9ed1ac44d8188b3498483166e25ff4d0a59 scripts/fwd/otkrytie_harj_fwd.py
```
Пакеты, при которых заморожен раунд Ж-248 (`FREEZE_v2.json`, `packages`): python 3.9.6, numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, torch 2.8.0, xgboost 2.1.4, lightgbm 4.6.0. Новый раунд обязан проверять те же версии; при другой версии побитная сверка архивных строк может сломаться.

**Действующие правила процедуры DRe** (то, что закрепляется, — из `W15/DR/CARD.md` разд. 3–5 и кода `wdr_walk`):
- **Перестановка:** бар 1 на месте, бары 2…K переставляются вместе с внутрибарным разрывом и экстремумами. R = 1000, поток `default_rng([84199, s.toordinal()])`, перестановка только внутри своей сессии.
- **Вход и нормировка:** x = E/RV дня d; z̃ = clip((x − mean_T)/sd_T, ±4), ddof 1.
- **Подгонка:** θ̂ = argmin mean_T[U e^{−Xθ} + Xθ] + 0,25·θ₁², U = RV/W9, Ньютон до |∇| ≤ 1e-12.
- **Обрезка:** ln A = clip(h; min_T h, max_T h) − ln mean_T e^{h}; k_T не применяется.
- **Окно:** расширяющийся пул t⁺ ≤ D, переоценка в первый торговый день месяца, включение ≥ 630.
- **Возврат к W9:** до включения и при отсутствии конечного x F = W9 копией.
- **Свойство:** |mean_T A − 1| ≤ 1e-12, 0 обрезанных строк T на каждом активном месяце (`ws_walk._prop_bad`).

## 5. Объём инженерной работы до первого выпуска (оценка; ничего не начато)

| № | работа | исполнитель | оценка |
|---|---|---|---|
| E1 | Загрузчик нового раунда SBER, 16 бумаг и IMOEX (новый каталог; перекрытие 03…10.11 побарно = fwd; дневные неизменяемые файлы; правило «основная сессия d завершена»; манифест с sha) + проверки по образцу `fwd_*_check` | kodir + тест другого kodir | 0,5 дня |
| E2 | Источник нового раунда: склейка «архив + fwd + fwd2», cut без зашитой последней сессии, замок раунда; календарь пар и t⁺ по расписанию | kodir | 0,5 дня |
| E3 | Бегун узлов Z1–Z7 на cut = d по образцу `otkrytie_raschet` (замороженные `build_*` импортом). Сверка: строки ≤ 2026-11-10 = `new/*.parquet` побитно или 1e-12 | kodir | 0,5–1 день |
| E4 | Загрузчики продлённых кадров и вызов замороженных `walk` для Z8–Z18 (W5-G, C/CM, S-RCK, склад W1-A и W1-A1, склад K, W8-U1, W9-U1n, wdr, DRe и DRr). Сверка: на 2198 архивных парах продление = сохранённые ряды побитно; на каждом шаге — PIT-тест обрезки, как в Ж-248 | 2 kodir параллельно | 1,5–2,5 дня |
| E5 | Тесты с мутациями (класс № 30, 142, 146, 164, 174, 182 в), независимая сверка, заморозка раунда (sha разд. 4 + новые модули), «зафиксировано» координатора | тестировщик, проверяющий, координатор | 1 день |
| E6 | Критерии Ж-301 п. 4 (горизонт, HAC, семейство) — до первой цели 30.11 06:50 | статистик (параллельно) | 0,5 дня |

**Итого 4–5,5 рабочих дня (оценка)**, при параллельной работе 2–3 агентов — к вечеру 27.11 (p50). Расход счёта (оценка, замеров нет):
- обычный день — 5–10 мин: K2/K3 ≈ 21 с на d (замер Л2), cfg8 полный ход ≈ 90 с (замер Л4), остальное — секунды или минуты;
- день переоценки (01.12) — до 1 ч (❓ 4).

**Формат записи выпуска** (черновик для координатора; утверждает он), `"v": "dre-fwd-1"`. Одна строка на пару:
- d, t⁺_ожид;
- `issued_at` по `date`;
- F_DRe, F_DRr, F_W9;
- ln A DRe и DRr;
- `active`, `masked`;
- `retro` (true для t⁺ ≤ 2026-11-27);
- sha кода раунда, sha входов дня, окно данных (begin ≤ d 18:40), задержка (`issued_at` − d 18:50).

Записи только дописываются. Каждая строка дня фиксируется коммитом (или sha в журнале) до начала ближайшей сессии.

**Модель угроз загрузчика (сеть):**
- Сервера нет; всё лежит на Маке.
- Наружу уходят только HTTP GET к `iss.moex.com` без ключа и авторизации. `.env` и ключи не нужны, агент их не видит.
- Если связи нет или страница не пришла (≤ 3 повтора), выпуск дня не делается. Ничего не подставляется (Д4). День помечается «нет выпуска»; цель t⁺ этой пары в перспективный счёт не входит.
- Если загрузка опоздала после начала сессии t⁺, пара становится ретроспективной.

## 6. Отступления и вопросы

**Отступление** от GATES_F (своя ошибка постановки):
- В CHECK гейтов записано `python3 -I`. В окружении numpy и pyarrow стоят в пользовательском каталоге, поэтому `-I` даёт `ModuleNotFoundError`, а системный python 3.9 не знает `-P`.
- Скрипты запускаются как `python3 <скрипт>` из scratchpad. Это мои файлы, чужого кода рядом нет.
- Гейт G2 проверяется `closure.py --paths` (граф входов по путям в коде) и `doc_chk.py chain`. Отдельного `chain.py` нет — это тот же скрипт.

**Вопросы:**
- ❓ 1 (для координатора, класс A владельцу). Чтобы продлить выпуск за последнюю сессию 2026 г., нужно сделать по архивному расписанию три вещи:
  - обучить энкодер TCN-w5 2027 на барах < 01.01.2027;
  - выбрать И2 2027 для K2/K3 (LOYO по годам ≤ 2026);
  - оценить θ^2027 склада W1-A.

  Пакет Ж-301 запрещает переобучение, а Ж-247 п. 6 разрешает «ранее зафиксированные алгоритмы и расписания». Умолчание: выпуск останавливается на d = последняя сессия 2026 г. до решения владельца. Срок — до 25.12.2026.
- ❓ 2 (для `issledovatel`). Какова задержка свечей ISS без авторизации для TQBR и индекса IMOEX (15 мин или в реальном времени)? Умолчание: 15 мин, выпуск после 19:05. Срок — до E1.
- ❓ 3 (для `issledovatel`). Нужно расписание MOEX на 28–29.11, декабрь 2026 и январь 2027 (рабочий ли день 31.12.2026, первая сессия 2027 г., сессии выходного дня) со временем объявления — для строк `W5_CALENDAR_PIT.csv` (gap^PIT) и календаря пар. Умолчание: неподтверждённый будний день — рабочий (gap = 0 по правилу 11.3), сб и вс — неторговые. Срок — до 30.11.
- ❓ 4 (для kodir E4). Время помесячной переоценки S-RCK и W1-A1 на одном месяце не замерено. Умолчание: до 1 ч. Замерить на архивном месяце 2026-11 при сверке.
