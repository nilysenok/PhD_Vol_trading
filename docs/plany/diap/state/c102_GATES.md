# Интеграционные гейты C102

G1 CHECK: git show b805ac5d2:docs/plany/diap/kartochki/C102.md
EXPECT: шесть механик/параметры/допуск до первого расчёта.
EVIDENCE: b805ac5d2; cap и единицы основной книги
уточнены до реализации. Дорогой допуск не ослаблялся.

G2 CHECK: pytest tests/diap/test_c102_research.py
EXPECT: известные события, partial fees, frozen state,
cap, missing bars, div, next-bar, future corruption и мутации.
EVIDENCE: 46 PASS до истории у автора/проверяющего/
аудитора/родителя; затем 49 PASS с guard existing-out.
Личный объединённый pytest: 1845 passed,
1088 deselected; новая синтетика отдельно 123 PASS.

G3 CHECK: c102_reproduce.py --check
EXPECT: шесть центров/контроли, данные <=2021-12-30,
полный учёт и SHA, честный отказ либо полный допуск.
EVIDENCE: первый run exit0, 8 START/8 SUCCESS,
по 4 CSV строки/стратегию; maxbar2021-12-30 18:40;
6 первичных отказов, соседей/открытий нет. SHA28/28.

G4 CHECK: c102_independent.py --out NEW_DIR --author JSON
EXPECT: побарные позиции, деньги и метрики совпадают.
EVIDENCE: independent exit0, 102 полных позиционных
массива f8 совпали; основные/годы/R1/R2/без5%/мера
до 7,105e-15. Артефакты и manifest персистированы.

G5 CHECK: личные повторы родителем обеих команд/тестов
EXPECT: идентичные вычисленные поля и независимый PASS.
EVIDENCE: parent guarded independent в новом out exit0
PASS102arrays; parent author --check exit0 readonly;
formatter --check exit0, таблицы максимум54символа.
Parent extra_check C100/C101 exit0, все12aux PASS.

G6 CHECK: штатные генераторы, журнал/передача, git commit
EXPECT: факты и ограничения записаны, все гейты закрыты.
EVIDENCE: штатный отчёт и пакет пересобраны; пакет,
дивиденды и реестр --check exit0. Свежий аудит5/5,
Д-129/передача/циклы обновлены; финальная фиксация
в общем коммите C100–C102, C103 уже предзаписан.
