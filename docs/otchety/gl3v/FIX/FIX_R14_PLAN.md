# FIX R14 — записка кодера листа Л2а дирижёру (02.12.2026)

> **СТАТУС R14 (03.12.2026, 22:50, дирижёр по Ж-347): ПРОВЕРЕН И ВЫПУЩЕН.** Полная проверка `zsh scripts/gl3v_check.sh` на коммите `a3f5ec744` (старт 22:18, конец 22:47): RC=0; pytest — 6 701 passed, 30 skipped, 5 xfailed, 0 красных (четыре части: 1784 / 1553 / 1635 / 1729); `--check` — 177 зелёных из 177; отслеживаемые файлы за время проверки не менялись. Логи — вне каталога выпуска: `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/r14_full3`. Действующий выпуск — **R14**: манифесты `FIX_h{1,5,22}.json`, отчёт `OTCHET_R14.md`, живые `TAB/`, `SVOD/`, `PRES/`, `COVERAGE/`, `STAT/`. После заморозки `4098f1eb3` числа, ряды, версии и роли манифестов не менялись; изменены пометка `hp.note` версии `T3S2.R2` (Л13) и тексты таблицы 2.8 главы 2 (Л14–Л19) — толкования (147), (148). Запись ниже (02.12) — история.
>
> **Прежний статус (02.12.2026, 12:4x, дирижёр по Ж-333): НЕ ПРОВЕРЕН.** Заморожен на коммите `9010324d`, манифесты `FIX_h{1,5,22}.json`. Полная проверка не пройдена: её остановили на середине. До полной проверки действующий выпуск — **R13**:
> - манифесты `FIX/arhiv/FIX_h{1,5,22}_9010324d.json` и `FIX_R4_SPEC_9010324d.csv`;
> - отчёт `OTCHET_R13.md`;
> - таблицы и отчёты в состоянии коммита `9010324d`, когда цепочка записи R14 ещё не выполнялась.
>
> Живые выходы R14 (`OTCHET_R14.md`, `TAB/`, `SVOD/`, `PRES/`, `COVERAGE/`, `STAT/`) — черновик. Ссылаться на них нельзя.

Код выпуска готов (`RELEASE = 14`). **Заморозка не сделана**, манифесты `FIX_h*.json` (R13) не тронуты. `python3 -W ignore -m models_v2.gl3v.common.fix_h --plan 1|5|22` — «Готово к заморозке: да».

## 0. Что входит в R14

| Пункт | Что | Где |
|---|---|---|
| 1 | HAR-J h5: простая и рекомендованная — `UPR11.HJ5.S1` (КЛ0; М17 full 0,6324 при цели 0,74; потеря +1,54 % при допуске 3,0 %; оценок 15 вместо 45). `UPR11.HJ5.C1` остаётся отдельной строкой роли «минимальная, коэффициенты фиксированы» (не рекомендованная). Прежняя `T1S7.h5.Z.E2P6` — extra «вытеснена S1 по (141)». Ворота full — строка в `UPR11/S1_FULL.md` (`fix_h_s14.s1_full_ok`) | `common/fix_h_s14.py`, `fix_h_s15.py`, `FIX/FIX_R14_SPEC.csv` |
| 2 | `K1_POTOLOK.md --check`: шапка хранит отпечаток точных версий FIX (`rep.exact_fp`), а не sha живых манифестов — проверка не краснеет от следующих выпусков; тест на строки сигнала h5 (`K1s`, h = 5, все окна) | `t4k1p/rep.py`, `tests/test_gl3v_r14_k1p.py` |
| 3 | Раздел 2.5 главы 2: HAR-J h1 — `UPR11.HJ1.R9`, h5 — `UPR11.HJ5.S1` и строка `UPR11.HJ5.C1`; числа из `UPR11/decisions_HJ*.json`. Таблица `TAB/CH2/2_5_modeli.csv` (t2tab): роль `extra:минимальная…` входит отдельной строкой | `GL2/scripts/build.py`, `upr_check.py`, `t2tab/t_feat.py` |
| 4 | Замечания `VERIFY_K1LINE.md`: «с сигналом» — Холм m = 9 (основная колонка), m = 3 рядом «справочно»; литералы 99/100, 36, 200 читаются из источников; мутант «цель 0,300 достигнута в прозе» ловится | `t4k1u/vkl.py`, `otd/r13k1.py`, `otd/r11chk.py` |

`files_by_window` S1: `dev` — один файл `.dev.`, `full` — один `.full.` (зёрен нет; № 223 (а)).

## 1. Порядок для дирижёра

1. Закоммитить код листа. REV = этот коммит.
2. Архив R13 и слияние наложения:

```
REV14=$(git rev-parse --short=8 HEAD)
for h in 1 5 22; do cp docs/otchety/gl3v/FIX/FIX_h$h.json docs/otchety/gl3v/FIX/arhiv/FIX_h${h}_${REV14}.json; done
cp docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv docs/otchety/gl3v/FIX/arhiv/FIX_R4_SPEC_${REV14}.csv
python3 -W ignore -m models_v2.gl3v.common.fix_h_s15 --merge
```

3. Заморозка: `rm` трёх манифестов, `--freeze $h $(git rev-parse HEAD)`, `--check $h` ×3.
4. `--write` цепочки в порядке R13 (`FIX_R13_PLAN.md` п. 1.5), затем `--check` тех же; в конце `python3 docs/otchety/gl3v/GL2/scripts/build.py` и обновить PIN в `GL2/scripts/lib.py`: после заморозки sha `FIX_h{1,5,22}.json` и производных разойдутся (`inputs_check`).
5. Тесты: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,r11*,r12*,r13*,r14*,k1line*,t4k1*,t2tab*,t2019*}.py docs/otchety/gl3v/GL2/scripts/test_gl2_checks.py`.

## 2. Закрепляющие R13 тесты (красные сейчас, правит тестировщик)

- `tests/test_gl3v_r13_t400.py::test_release_is_13` — литерал `RELEASE == 13`.
- `tests/test_gl3v_r13k_harj.py::test_roles_and_exact_unchanged[5]` и `::test_without_verdict_freeze_is_refused_only_for_that[5]` — ждут `UPR11.HJ5.C1` как простую/рекомендованную h5 (NEW[5]).
- `tests/test_gl3v_k1line_vkl.py::test_with_signal_actual_m3_and_reference_m3_next_to_main`, `::test_report_text_has_both_versions_and_missing_pairs` — закрепляют `m_main == 3` и `isnan(p_holm_m9)` для «с сигналом»; теперь m_main = 9, m = 3 — справочно (`m_ref`).
- Возможно после заморозки: `test_gl3v_r13_t2tab`, `test_gl3v_r13k_*` с C1 как простой h5 в манифесте.

Прогон `tests/test_gl3v_{fix*,r11*,r12*,r13*,k1line*,t4k1*,t2tab*}.py`: 617 зелёных, 5 красных (перечень выше), 12 пропущено.

## 3. Не закрыто

- Заморозка, архив, слияние, `--write` цепочки, пересборка GL2 после заморозки — дирижёр.
- Вердикт независимой проверки `UPR11.HJ5.S1` — «воспроизведено» (`VERIFY_STATUS_ITOG.csv`, `VERIFY_S1.md`).
- Тест 2019 (`t2019`) для S1 вместо C1: `t2019 --register` до счёта не выполнялся; числа таблиц 3.x с HAR-J h5 — решение координатора.
- Таблицы 3.1–3.5 из рядов и «сильнейшая HAR-J рядом с гибридом» — вне листа Л2а.
