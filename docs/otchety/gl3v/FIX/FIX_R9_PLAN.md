# FIX R9 — записка кодера листа Р7-R9 дирижёру (30.11.2026)

Код выпуска R9 готов (`RELEASE = 9`); `--plan 1`, `--plan 5`, `--plan 22` — «Готово к заморозке: да». Манифесты `FIX_h{1,5,22}.json` в репозитории по-прежнему R8: заморозку, архив R8, `--write` отчётов и коммит делает дирижёр (листу коммитить запрещено, а манифест называет коммит, в котором лежит код его построения). Репетиция всей цепочки в песочнице — зелёная (`IZMENENO_R9.md`).

## 1. Порядок для дирижёра

1. Закоммитить код листа (файлы владения — `IZMENENO_R9.md`, «Изменения кода») и `FIX/FIX_R4_SPEC.csv`. REV = этот коммит.
2. Архив R8 (имя архива — первые 8 знаков коммита нового манифеста; внутри — манифест R8):

```
REV9=$(git rev-parse --short=8 HEAD)
for h in 1 5 22; do cp docs/otchety/gl3v/FIX/FIX_h$h.json docs/otchety/gl3v/FIX/arhiv/FIX_h${h}_${REV9}.json; done
cp docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv docs/otchety/gl3v/FIX/arhiv/FIX_R4_SPEC_${REV9}.csv   # спецификация R8 — из коммита ПЕРЕД п. 1: git show HEAD~1:docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv
```

Внимание: копия спецификации в архив должна быть спецификацией R8, а не R9: `git show <коммит до п. 1>:docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv > .../arhiv/FIX_R4_SPEC_${REV9}.csv`.

3. Заморозка (`--freeze` отказывает, если файл есть, поэтому прежний убирается; в git это правка файла):

```
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for h in 1 5 22; do rm docs/otchety/gl3v/FIX/FIX_h$h.json; done
python3 -W ignore -m models_v2.gl3v.common.fix_h --freeze 1 $(git rev-parse HEAD)
python3 -W ignore -m models_v2.gl3v.common.fix_h --freeze 5 $(git rev-parse HEAD)
python3 -W ignore -m models_v2.gl3v.common.fix_h --freeze 22 $(git rev-parse HEAD)
for h in 1 5 22; do python3 -W ignore -m models_v2.gl3v.common.fix_h --check $h; done   # «ряды и числа совпали» ×3
```

4. Снимок: `python3 docs/otchety/gl3v/FIX/snap_w8.py snap /tmp/before.json` — до п. 5, `snap` после, `diff` — для сверки с `IZMENENO_R9.md`.
5. `--write` в порядке (rc 0 все; `stat.ni_fix` — до `stat.final`: NI_FIX — вход `FINAL_*`, иначе `stat.final --check` красный): `stat.ni_fix`, `stat.final`, `stat.tekushchie`, `stat.slozhnost`, `tab3`, `fig4.build`, `svod.build`, `pres.build`, `cov.build`, `otd.build`, `stat.r9_znach`, `otd.otchet` (все — `python3 -W ignore -m models_v2.gl3v.<модуль> --write`); затем `--check` тех же и `otd.build --check-known`, `otd.otchet --check-known`, `dx5.gen --check`.
6. Тесты: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,stat*,tab3*,svod*,cov*,otd*,pres*,fig4*}.py`; красные класса (а) — `FIX/RED_R9.md` (ожидания R8) правит тестировщик.

## 2. Что в R9

См. `IZMENENO_R9.md`, таблица «Что в R9» и раздел «Р7-R9b». Решения (125) Б1–Б3 в коде (лист Р7-R9b, 30.11): HAR-J h22 — точная `T1c10.J1b` (= простая = рекомендованная), `T1-FULL-FINAL` — «прежняя точная»; HAR-J h5 — точная `T1-FULL-FINAL` (метка «(92) п. 3» остаётся, ❓ толкование: `T1c10.E1` 0,3739 < 0,3740); реестр вердиктов — строки с id `T1S7.h5.Z.E2P6` читает код; у канала без `frame.ref` справочной строки резерва нет. Отступления ↺: `T2S5.S1` — точная + простая + рекомендованная на h1.
Репетиция R9b в песочнице: `--plan 1|5|22` — «Готово к заморозке: да» ×3; freeze/check ×3 и `--write`/`--check` 12 генераторов — rc 0.

## 3. Не закрыто в листе

Живая заморозка и `--write` (п. 3–5 выше) — после коммита. До них живые `--check` потребителей красные (манифесты R8 без R9-версий; ожидаемо, класс (а)).
