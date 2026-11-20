# GATES — E1: загрузчик нового раунда данных ISS (`scripts/dannye/fwd2_m10*.py`), kodir-автор, 20.11.2026

Проверки автора — `SP/t_e1.py` (подменённая сеть, временный каталог, без сети). SP = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e1`.
Команда для всех: `python3 SP/t_e1.py <имя>`; ожидание — строка `OK <имя>` и rc 0. Тесты пакета (`tests/test_fwd2_m10*.py`) пишет другой агент.
Файлы: `fwd2_m10.py` (164 стр.), `fwd2_m10_io.py` (141), `fwd2_m10_check.py` (92). Прогон 20.11.2026 19:5x MSK, Python 3.9.

## G1 — main пишется только при баре 18:40 и now ≥ d 18:50 + задержка; бары begin ≤ 18:50
CHECK: python3 SP/t_e1.py main_rule
EXPECT: OK main_rule
EVIDENCE: OK main_rule, rc 0 (18:49 и 19:04 — нет main; 19:05 — main 54 бара до 18:50; без бара 18:40 — «нет бара 18:40», не пишется; delay < 10 — отказ)

## G2 — full пишется только после конца дня d (now ≥ (d+1) 00:00), содержит все бары дня
CHECK: python3 SP/t_e1.py full_rule
EXPECT: OK full_rule
EVIDENCE: OK full_rule, rc 0 (23:59 — нет full; 00:00 следующего дня — full со всеми барами)

## G3 — файл дня неизменяем: тот же — no-op, иной — отказ до записи чего-либо
CHECK: python3 SP/t_e1.py immutable
EXPECT: OK immutable
EVIDENCE: OK immutable, rc 0 (повтор — no-op, снимок каталога и манифеста тот же; иной close у одного инструмента при новом дне у другого — отказ, снимок не изменился)

## G4 — манифест только дописывается (цепочка prev-sha), поля по заданию; правка старой строки ловится `--check`
CHECK: python3 SP/t_e1.py manifest
EXPECT: OK manifest
EVIDENCE: OK manifest, rc 0 (правка строки, удаление первой, обрезка \n, перестановка — FAIL; no-op не меняет байты)

## G5 — перекрытие 03…10.11 побарно с data/fwd/*: расхождение (сдвиг бара, иной close/volume, лишний/недостающий бар, нет дня) — стоп без записи; `--check` ловит то же
CHECK: python3 SP/t_e1.py overlap
EXPECT: OK overlap
EVIDENCE: OK overlap, rc 0 (6 мутантов — отказ, ни одного parquet; `--check` на расхождении FAIL)

## G6 — реальные data/fwd/* как «ответ сети» (бары с 03.11; 18 инструментов, 03…10.11) через загрузчик во временный каталог: перекрытие сходится, `--check` rc 0
CHECK: python3 SP/t_e1.py real_fwd_replay
EXPECT: OK real_fwd_replay
EVIDENCE: OK real_fwd_replay, rc 0 (записано 288 = 18 × 8 дней × main/full, пропусков 0, проверок 2595, FAIL 0)

## G7 — сеть: пустой ответ, обрыв, неразбираемый ответ, обрыв второй страницы, NaN — день/инструмент не пишется, подстановок нет, остальные инструменты пишутся
CHECK: python3 SP/t_e1.py network
EXPECT: OK network
EVIDENCE: OK network, rc 0

## G8 — `--check` только читает (содержимое и mtime файлов до/после совпадают, отсутствующий каталог не создаётся) и ловит: подмену файла, лишний файл, потерянный файл, запись раньше срока
CHECK: python3 SP/t_e1.py check_readonly
EXPECT: OK check_readonly
EVIDENCE: OK check_readonly, rc 0

## G9 — только GET к iss.moex.com, без ключа, пауза ≥ 0,3 с, ≤ 3 повтора (константы и код — старого `fwd_sber_m10.get_text`); запрос и разбор — импорт старых загрузчиков без их правки
CHECK: python3 SP/t_e1.py reuse_static
EXPECT: OK reuse_static
EVIDENCE: OK reuse_static, rc 0

## G10 — старые файлы и data/fwd/* не изменены (sha до/после, 861 файл), py_compile, каждый файл ≤ 200 строк, data/fwd2 не создан
CHECK: python3 SP/t_e1.py untouched
EXPECT: OK untouched
EVIDENCE: OK untouched, rc 0

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
