# S-T-DATA — метки лаговой передачи ℓ, тождество, условие C0 — kodir, 12.11.2026 22:02 по date

Ориентир: ~25м · ≤ 2 процессов
Токены: порогов нет (Ж-244).
Блок владельца: Ж-262, Ж-263 (квитанции выданы: да, 21:29, 21:36)

## Цель
Модули `models_v2/s18/t_data.py`, `t_data_chk.py` по `docs/otchety/harj_struct/S_T_SPEC.md` (коммит 4a1281c1, sha256[:16] 48373660ce40d868) разд. 2, 3, 6, 8 и **11.1** (владение, импорт без правок, гейты D.G1–D.G4). Выходы: `data/regen/harj_struct/T/labels.parquet`, `T/feat_t.parquet`, `docs/otchety/harj_struct/S_T_C0.csv`, `S_T_DATA.md`, ключ `S.T.C0` в `docs/otchety/harj_x1/CHECKPOINT.json` (**слиянием ключей**: прочие ключи побайтно не меняются, формат файла сохраняется — sort_keys, ensure_ascii=False, indent=1, без завершающего перевода строки; проверить чтением до записи).
Прогнозов, реестра, ключа `S.T.registered` не писать. Цель t⁺ и пары D_M не читать; C0 — только сессии 2015-01-05…2017-12-29.

## Владение
- `models_v2/s18/t_data.py`, `models_v2/s18/t_data_chk.py`
- `data/regen/harj_struct/T/labels.parquet`, `data/regen/harj_struct/T/feat_t.parquet`
- `docs/otchety/harj_struct/S_T_C0.csv`, `docs/otchety/harj_struct/S_T_DATA.md`, `docs/otchety/harj_struct/GATES_T_DATA.md`
- ключ `S.T.C0` в `docs/otchety/harj_x1/CHECKPOINT.json`

## Входы
- Спецификация — разд. 11 «Входы» (таблица sha256[:16]); сверить до начала, расхождение — стоп и доклад.
- Код только импортируется, без правок (разд. 11.1 «Импорт без правок»).

## Гейты
`templates/GATES.md` → `GATES_T_DATA.md`: D.G1–D.G4 ровно с CHECK/EXPECT разд. 11.1. D.G5 (pytest) закрывает дирижёр после тестов тестировщика. Пороги C0 не менять; если C0 ложно — это результат, а не дефект: записать как есть и доложить.

## Обязательные правила
`.claude/rules/polnota.md`, `.claude/rules/orkestratsiya.md`, `.claude/rules/proverka.md`, `.claude/rules/mutations.md`, `.claude/rules/dannye.md` (Д1, Д3, Д4, Д5).
Тесты пишет тестировщик, не ты; `tests/` не трогать. `import torch` первым, если нужен; потоки torch = 1 (класс № 152).
`--check*` только читают: sha256 выходов до и после.
Блоки владельца принимаются только в main (Ж-115).
Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `> log`; файлы — только Write/Edit.

## Запрещено
- правка существующих модулей (`c_*`, `cm_*`, `r_*`, `rd_*`, `b10_*`, `a_*`, `s9`–`s17`) и сохранённых рядов;
- чтение `.env`, `test_locked/`, опционных данных, RVI, `data/fwd/models/OPENED_HARJ_FWD*.json`;
- запись вне владения.

## Формат отчёта
`templates/otchet_agenta.md`, ≤ 500 слов: первой строкой — C0 истинно/ложно с ā, интервалом и двумя корреляциями; реестр «закрыто N из M»; CHECK-команды для перезапуска.

## Лимит процессов
≤ 2.
