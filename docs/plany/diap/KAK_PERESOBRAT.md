# Как пересобрать всё с чистого листа (M9a, замечание 6 аналитика кода круга 4)

Команды запускаются из корня копии (`python3 scripts/diap/…`), по порядку. Рядом с каждой — время (машина загружена другими сессиями —
цифры измерены в таких условиях, на свободной машине быстрее), ожидаемый результат и команда, которая проверяет его. Данные после
03.02.2026 и `test_locked/` не читаются ни одним шагом. Время — по `date` машины (Мак, 12 ядер). Что проверено запуском сейчас, а что
взято из отчётов (с названием отчёта) — помечено в колонке «Проверено».

## Что нужно до начала
- Python 3 с `numpy`, `pandas`, `pytest` (как в `requirements`/окружении проекта); сети не нужно, данные уже в `data/` (ряды цен) и в
  `docs/plany/diap/` (ставка `stavka_klyuchevaya.csv`, цели `celi_chestnyj.csv`, карточки `kartochki/`, журнал `ZHURNAL.md`).
- Свободно ≥ 3 ГБ на диске; не больше 4 процессов одновременно (`--processy 4` — пул из четырёх).
- Чтобы начать с чистого листа, удалите только производное: `docs/plany/diap/vyhod/m` (кэш и части), `reestr_popytok.csv` и
  `reestr_pechat.csv` (если пересобираете реестр), `tables/m_*.csv`. Прежние реестр и печать — в git; пересчёт частей и таблиц
  реестр не трогает (части и таблицы воспроизводятся по нему: `m_perestroit.py`, `m_vosstanov.py`).

## Порядок команд

| № | Шаг | Команда | Время | Ожидаемый результат | Проверка | Проверено |
|---|---|---|---|---|---|---|
| 1 | L7: справочные варианты | `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --processy 2` | ≈ 20 мин (1171 с при двух процессах, `L7_OTCHET.md`) | `pozicii_A_varianty.parquet` SHA-256 `47797723…`, `parametry_A_varianty.csv` `9518967d…` | `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --check` → `OK`, код 0 (3–4 с) | проверка — запуском (OK, код 0); полный прогон — по `L7_OTCHET.md` |
| 2 | Кэш позиций всех конфигураций S5, S6 | `python3 scripts/diap/m_kesh.py --vyhod docs/plany/diap/vyhod/m --processy 4` | 1870 с при 4 процессах и загруженной машине; 2782 с при 3 (`M1_OTCHET.md`) | `manifest.json`: 17 рядов, `max_data` = 2026-02-03; все `sha256_ryady` совпадают с файлами `ryad_<бумага>.npy` | см. ниже «Проверка кэша» | проверка — запуском (0 расхождений из 17); сборка — по `M1_OTCHET.md` |
| 3 | Контроль кэша | `python3 scripts/diap/m_kontrol.py --vyhod docs/plany/diap/vyhod/m` и `… --daty` | минуты (30 случайных рядов, ансамбли V0 и V1) / секунды (`--daty`) | `max разность 0.0`; `макс. дата … ≤ 2026-02-03: True` | код возврата 0 | по `M1_OTCHET.md` |
| 4 | Круг 0 (эталоны E1/E2, потолки, границы) | `python3 scripts/diap/m_diagnostika.py --processy 4` | ≈ 6–7 мин (E1 146 с + E2 200 с при 4 процессах) | в реестре 5 строк круга 0; таблицы `m_etalony.csv`, `m_potolki.csv`, `m_nizhnyaya_granica.csv`, `m_pustye_yachejki.csv`, `m_sdelki_ansambl.csv` | `python3 scripts/diap/m_proverka.py --shagi "круг 0,M1"` (пересчёт круга 0 и таблиц M1 без записи; 146 + 265 с) → `OK` | проверка — по `M8a_OTCHET.md` (746 с вся цепочка) |
| 5 | Круги 1–5, для каждого N по порядку: сначала режим 2018–2021, затем тест | `python3 scripts/diap/m_krug.py --kartochka K<N> --krug <N> --period validaciya`, затем `python3 scripts/diap/m_krug.py --kartochka K<N> --krug <N>` (`--processy 4` по умолчанию) | K1: тест 1257 с, валидация ≈ 7 мин; K2: 396 с и 168 с; K3: 615 с и 291 с; K4: 311 с и 185 с; K5: тест 522 с, валидация 1185 с (4 процесса, load average ≈ 30; на свободной машине в 2–3 раза быстрее) | строки реестра круга N (по числу вариантов карточки), строки в `m_validaciya.csv`, таблицы `m_krug<N>_varianty.csv`, `m_pary.csv`, `m_luchshij_*.csv`, `m_vybor_po_validacii.csv` | повтор той же команды: «к счёту 0», файлы без изменений; `python3 scripts/diap/m_perestroit.py` → расхождений нет | см. отчёты кругов; K5 — запуском в M9a |
| 6 | Разведка соседей № 501 (только 2018–2021, не попытки) | `python3 scripts/diap/m_razvedka.py` | минуты | `tables/m_razvedka_sosedi.csv`; контроль № 501 = 0,650 / 0,51 % / 46; реестр и `m_validaciya.csv` не меняются | в таблице есть строка контроля, `git diff` реестра пуст | запуском в M9a |
| 7 | Устойчивость лучших вариантов (второй период, хвост, сделки, сдвиг, бутстрап) | `python3 scripts/diap/m_ustojch.py`, затем `python3 scripts/diap/m_ustojch.py --otchet` | мин. (`M7_OTCHET.md`) | `tables/m_ustojch*.csv`, `m_period2.csv`, `m_hvost.csv`, `M7_OTCHET.md` | `python3 scripts/diap/m_ustojch.py --check` → код 0 | запуском в M9a |
| 8 | Отчёт владельцу (три файла) | `python3 scripts/diap/m_otchet.py` | секунды | `ITOG_CHESTNYJ.md`, `OTCHET_CHESTNYJ.md`, приложение | `python3 scripts/diap/m_otchet.py --check` → код 0 | запуском в M9a |
| 9 | Проверки | быстрая: `python3 scripts/diap/a_proverka.py` (≈ 2–4 мин); полная: `python3 scripts/diap/m_proverka.py` (≈ 15 мин, с пересчётом круга 0, M1, выборочным пересчётом подтверждений и мутациями) | | `OK` (все шаги) | последняя строка вывода — `OK` | запуском в M9a |

## Этап «Ц» (S5 Pivot Points, S6 VWAP; круги 7+): команды и порядок

Контракт — `C_KONTRAKT.md` (+ `C_KONTRAKT_DOP2.md`), правила — `ZHURNAL.md` (Д-017, Д-018, Д-019). Все команды — из корня копии, данные 2022+ читает **только** `--vorota` (по пропуску дирижёра) и `luchshij_c.py --ustoj` (по строке `propuska_ustoj.csv`). После любой правки файла `c*.py` меняется `sha_koda`: перед открытиями — `--run` по всем карточкам заново и новый пропуск.

| № | Шаг | Команда | Результат |
|---|---|---|---|
| 1 | Карточка (до счёта) | вручную: `kartochki/C<N>_varianty.json` + `kartochki/C<N>.md`, коммит ДО счёта | сетка и допуск объявлены |
| 2 | Прогон на разработке | `python3 scripts/diap/c.py --run C<N> [--processov 3]` | строки `cel/reestr.csv` и печати (только ≤ 30.12.2021) |
| 3 | Двойники (размер по мере) | `python3 scripts/diap/c.py --dvojniki C<N> C<N>d` | `kartochki/C<N>d_varianty.json` |
| 4 | Стресс-допуск круга 9 | `python3 scripts/diap/c_stress.py …` (лист Ц7б, `C_KONTRAKT_DOP2.md`) | файл `hash_originala,strategiya,dopushchen_d9` |
| 5 | Кандидаты к открытию | `python3 scripts/diap/c.py --kandidaty C<N>d[,…] [--dopusk <csv>] [--maks 4]` | список (ничего не пишет); пул — по хэшам карточек |
| 6 | Пропуска | независимая проверка; дирижёр вносит строки в `cel/propuska.csv` (`v, data, nomer, strategiya, hash, sha_koda, proveril`) | пропуск с текущим `sha_koda` |
| 7 | Открытие проверки | `python3 scripts/diap/c.py --vorota <№ строки реестра>` (по одному) | замок → git-коммит замка → чтение → `vorota.csv`, папка, `vorota_pechat.csv` → коммит результата |
| 8 | Таблица владельца | `python3 scripts/diap/c.py --otchet` | `cel/otchet.md` (строки ≤ 60 знаков) |
| 9 | Пакет лучшего варианта | `python3 scripts/diap/luchshij_c.py --luchshij`; устойчивость — `--ustoj <№>` (по разрешению) | `cel/luchshij*.md/csv`, `ustoj_prosmotry.csv` |
| 10 | Сверка | `python3 scripts/diap/c.py --check` (код 0/1: печать, git, пересчёт реестра, сверка открытий, ворота); открытия, сделанные до Ц7а, — один раз `c.py --pechat-vorot`; стресс-допуск — `python3 scripts/diap/c_stress.py C9 --check`; пакет лучшего варианта — `python3 scripts/diap/luchshij_c.py --luchshij --check`; тесты — `python3 -m pytest tests/diap -q -k test_c_` | код 0 у каждой |

Круг 10 (`C_KONTRAKT_DOP3.md`): стресс-допуск — `python3 scripts/diap/c_stress.py C10 [--check]` (условия — ключ `stress` карточки); сверка дивидендов на ценах разработки — `python3 scripts/diap/c_dividendy.py --sverka --check`; пересчёт открытого варианта на проверке текущим кодом (просмотр, по строке дирижёра в `cel/propuska_peresch.csv`) — `python3 scripts/diap/luchshij_c_peresch.py <№ строки реестра>`. После правки любого `c_*.py`: `c.py --run C10`, `--run C10d`, `--run C10p` (повторы, не попытки), `c_stress.py C10`, затем `--otchet`, `luchshij_c.py --luchshij` и все `--check`.

Круг 11 (`C_KONTRAKT_DOP4.md`): карточка `C11` — `c.py --run C11`, `c_stress.py C11 [--check]`, `c.py --dvojniki C11 C11d`, `c.py --run C11d`, `c.py --kandidaty C11d --dopusk docs/plany/diap/cel/dopusk_C11.csv --maks 4` (у S6 с выходом окном правило корреляции не действует — ключ карточки `bez_korr`). Соседи по выходу для пары круга 8 (просмотр, по строке дирижёра в `cel/propuska_ustoj.csv`) — `python3 scripts/diap/luchshij_c.py --ustoj <№ строки реестра пары с текущим sha_koda>` (сейчас 606 и 610); соседи пары отбора — `--ustoj <№ строки открытия>` (S5 — 645; по строке `propuska_ustoj.csv`). Сверка прежних файлов допуска — `c_stress.py C10 --check --sha <полный sha_koda строк C10>` (сверяются общие столбцы). После правки любого `c_*.py`: `--run C10`, `C10d`, `C10p`, `C11`, `C11d` (повторы), `c_stress.py C11`, `--otchet`, `luchshij_c.py --luchshij`, все `--check`.

Круг 12 (`C_KONTRAKT_DOP5.md`): карточка `C12` — `c.py --run C12`, `c_stress.py C12 [--check]`, `c.py --dvojniki C12 C12d`, `c.py --run C12d`, `c.py --kandidaty C12d --dopusk docs/plany/diap/cel/dopusk_C12.csv --maks 4` (правило корреляции действует для обеих стратегий). Раздел «Умолчания, принятые без владельца» таблицы владельца берётся из `cel/umolchaniya.md`. После правки любого `c_*.py`: `--run C10`, `C10d`, `C10p`, `C11`, `C11d`, `C12`, `C12d` (повторы), `c_stress.py C11`, `c_stress.py C12`, `--otchet`, `luchshij_c.py --luchshij`, все `--check`.

Круг 13 (`C_KONTRAKT_DOP6.md`): карточка `C13` — `c.py --run C13`, `c_stress.py C13 [--check]`, `c.py --dvojniki C13 C13d`, `c.py --run C13d`, `c.py --kandidaty C13d --dopusk docs/plany/diap/cel/dopusk_C13.csv --maks 2 --poryadok god_min` (порядок — по худшему году разработки). После правки любого `c_*.py`: `--run` всех карточек C10…C13d (повторы), **`c_stress.py C11`, `C12`, `C13` (пересборка файлов допуска — иначе их `--check` не сойдётся)**, `--otchet`, `luchshij_c.py --luchshij`, все `--check`.

Круг 23 (`C_KONTRAKT_DOP7.md`, поле `vyhod_rost`): карточка `C23` — `c.py --run C23`, `c_stress.py C23 [--check]`, `c.py --dvojniki C23 C23d`, `c.py --run C23d`, `c.py --kandidaty C23d --dopusk docs/plany/diap/cel/dopusk_C23.csv --maks 2 --poryadok god_min`. После правки любого `c_*.py`: `--run` всех карточек C10…C14d, C23, C23d (повторы), `c_stress.py C11`, `C12`, `C13`, `C14`, `C23`, затем `--otchet`, `luchshij_c.py --luchshij`, все `--check`. Круги 15–22 кода и карточек с вариантами не имеют (только просмотры разработки).

Круг 14 (кода движка не меняли): карточка `C14` — `c.py --run C14`, `c_stress.py C14 [--check]`, `c.py --dvojniki C14 C14d`, `c.py --run C14d`, `c.py --kandidaty C14d --dopusk docs/plany/diap/cel/dopusk_C14.csv --maks 2 --poryadok god_min`. Соседи пары отбора S5 (портфель) — `python3 scripts/diap/luchshij_c.py --ustoj 1050` (по строке `cel/propuska_ustoj.csv`; просмотр проверки).

## Проверка кэша (шаг 2)
Кэш лежит в git (`vyhod/m`). Манифест хранит SHA-256 всех рядов, входных цен и кода сборки; проверка без пересчёта:

```
python3 -c "import json,hashlib,pathlib; p=pathlib.Path('docs/plany/diap/vyhod/m'); m=json.loads((p/'manifest.json').read_text()); bad=[t for t,h in m['sha256_ryady'].items() if hashlib.sha256((p/f'ryad_{t}.npy').read_bytes()).hexdigest()!=h]; print('рядов', len(m['sha256_ryady']), 'расхождений', len(bad), 'max_data', m['max_data'])"
```
Ожидание: `рядов 17 расхождений 0 max_data 2026-02-03`. После пересборки кэша с нуля `git status --short docs/plany/diap/vyhod/m` должен быть пуст (байты те же; `M1_OTCHET.md`: все 34 SHA и манифест совпали при повторе), а ключ входов всех строк реестра не изменится (манифест входит в ключ).

## Что не воспроизводится побайтно
Время записи (`data_vremya`) в строках реестра и печати: пересоздание реестра с нуля даёт другие значения, поэтому хэш реестра в приложении
отчёта и цепочка печати с чистого листа не совпадают с прежними. Реестр только дополняется: пересобирать его с нуля не нужно — части и
таблицы воспроизводятся по прежнему реестру (шаги 5–8).

## Если изменился код движка или ключевой файл
Правка любого файла из `m_vhody.KOD_DVIZHKA` меняет ключ входов всех строк. Тогда: `python3 scripts/diap/m_pereschet.py --processy 3 --krugi 0,1,2,3,4 --zapisat` (подтверждение «старый ключ → текущий» пересчётом каждой строки; ожидание `НЕ СОВПАЛО: 0`; 100 мин при load average ≈ 30: круг 0 — 270 с, круг 4 — 726 с; вывод — «подтверждений 242, круг 0: 5; НЕ СОВПАЛО: 0»), затем шаги 5–9 в режиме повтора («к счёту 0»). `--pereschitat` вторую строку с тем же хэшем не дописывает (отказ с указанием этой команды).
