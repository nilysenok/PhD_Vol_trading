# GATES K64 + K15-53 — `ili` у S2 с `polosa` / `polosa_razryva`; JSON круга 53 (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K64_K15_53.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. Шаг 0: четыре сочетания загружены пробными JSON (образец AR01), причина каждого отказа названа по коду
CHECK: пробная загрузка (временный каталог); раздел «Дополнение K64» в `DVIZHOK.md`
EXPECT: для каждого сочетания — принято либо причина (а) / (б)
EVIDENCE: (1) `ili` polosa у S2 — отказ, вид (а) (`ili.proverit`, перечень K46); (2) `ili` polosa_razryva — то же; (3) vyhod_vremya S1 — принято; (4) S2 — принято — ЗАКРЫТ

G2. Для отказов вида (а) — запрет снят с прежним определением; прежние варианты не меняются
CHECK: python3 -m pytest tests/test_kontr_pr_k64_sochetaniya.py -q -p no:cacheprovider
EXPECT: зелёные; мутант на каждое снятое сочетание падает
EVIDENCE: 31 passed (мутанты: sila ili от основного, порог сторон не к ili, снята проверка «только S2», замена ветви polosa_razryva) — ЗАКРЫТ

G3. Регресс кругов 1–52 двумя половинами
CHECK: sh docs/plany/kontr/instrumenty/regress.sh 1 26 <каталог>; … 27 52 <каталог>
EXPECT: «plohih priznak: 0» дважды
EVIDENCE: «sravneno fajlov: 206; plohih priznak: 0» и «sravneno fajlov: 269; plohih priznak: 0» — ЗАКРЫТ

G4. JSON BE01–BE13 по карточке, список `KARTOCHKA_53.json`, толкования
CHECK: python3 -m pytest tests/test_kontr_pr_krug53_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 47 passed — ЗАКРЫТ

G5. Пробный счёт BE01 и BE03 на временной карточке во временный каталог
CHECK: `krug --karta 9053 --out <каталог>` (карточка удалена после счёта)
EXPECT: число сделок S2 BE01 против AR01; число выходов по времени BE03
EVIDENCE: S2 сделок «закрытие t» / «следующий бар»: AR01 63 / 55, BE01 577 / 541 (BE02 1124 / 778); BE03 выходов по времени S1 / S2 — 24 / 21 (из серий 75 / 70) — ЗАКРЫТ

G6. Тесты по теме (k2*, k3*, k4*, k5*, k6*, krug5*)
CHECK: python3 -m pytest tests/test_kontr_pr_k2*.py tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k4*.py tests/test_kontr_pr_k5*.py tests/test_kontr_pr_k6*.py tests/test_kontr_pr_krug5*.py -q -p no:cacheprovider
EXPECT: зелёные, кроме тестов, утверждавших снятый запрет
EVIDENCE: 6127 passed, 1 failed — КРАСНОЕ по заданию: test_kontr_pr_k46_hesh.py::test_oshibki_ili[kw4] (`ili` polosa у S2) — ЗАКРЫТ (с перечнем)

G7. Владение; счёт круга 53 не запускался; данные ≥ 2022 и `vorota/` не читались; файлы ≤ 500 строк
CHECK: git status --short; wc -l
EXPECT: только файлы владения
EVIDENCE: изменены ili.py, DVIZHOK.md; новые — тесты, BE01–BE13, KARTOCHKA_53.json, KRUG_53_opredeleniya.md, GATES; `moex_volatility/kontr/out/` — не мой (был до начала); файлы ≤ 240 строк — ЗАКРЫТ
