# Независимая проверка конкретных LG/XGB архивов

Результат: metadata и происхождение перечисленных файлов подтверждены.
Численный source admission не открыт. Это не доказательство отсутствия
других ранних архивов на дисках или в истории проекта.

## Что проверено

Независимый CHECK проецирует только date/ticker/part/seed/step/view,
с фильтром date < 2019, сверяет schema, группы, metadata fit cuts и SHA.
Проверены 2 LG файла, 204 XGB файла и 26 producer sources. Все 102
ранних period2 XGB файла побитно равны соответствующим обычным остаткам;
это копии, а не второй независимый источник. st39_cells.copy_old прямо
копирует ячейки и остатки прежних якорей. Модельные модули не импортировались.
Forecast/target столбцы, fit, новые метрики и закрытые исходы не читались.

## Точные блокеры

1. LG nh/h1/N.dev.parquet. Прямой producer: dev.run_dev → steps.run →
   steps.tr → steps.tr_step → save(part=tr_es). t3c10.fit.fit_step —
   сопоставимый прототип, но не прямой вызов этой N ветки. У step 2017
   fit заканчивается до 2016, однако ранняя остановка видит ES всего
   2016 через eval_set; f_es выдаётся этим же m после выбора итерации.
   Поэтому строки 2016 не являются прогнозами, выпущенными до своих origin.
   Та же проблема относится к ES 2018 шага 2019. Последующий refit
   не исправляет ранний выпуск и не тождественен ES-модели.

2. XGB T28lxc62gv100 (h1), T28lxc62gv25 (h5/h22), anchors 2017/2019.
   st35_stages строит эти доли из T12_28lxc62gvt, чей source —
   T28lxc62gvt_5. register передаёт gmulti/gtune реестру ST29.
   st29_group.final_group выбирает точку/n через st29_cell.load_per_year
   и st6_pick.pick_multi по кривым якорей 2017..Y включительно.
   Следовательно, при Y=2017 выбор использует validation 2016, а при
   Y=2019 — также 2018. windows.split определяет c.va как прошлый
   validation год; residuals выдаёт прогноз mv на этом c.va.
   st35_derive.common_parts берёт выбранные параметры и строит отдельные
   mv/mf на tune_train/final_train. Сжатие доли и запрет по выходным
   не устраняют selection clock и не делают mv тождественной closed mf.

3. LG nh/t19e/VAL18_CHLENY.parquet. val18.run сохраняет все четыре
   view и три seed; members.member → h5v.train_idx → fit.fit_on:
   обучение до конца 2017, 175 деревьев без runtime early stopping.
   Это конкретное положительное отличие от tr_es, но HP-clock иной:
   h5v.load → lgbm_t19.h5.spec_of → t3s2.spec_of(f3.STATE),
   t3s3.fit.STATE задаёт hp=common; берётся hy['2022'] для всех лет.
   us.lgbc.spec_of('L4') → t3c5.fit.spec_of('U5','full') → hp_ext
   строит HP2022 из медианы годовых HP2018..2021. Поэтому фиксированные
   175 деревьев и train cutoff сами по себе не доказывают ex-ante HP2018.
   Нельзя признать этот архив before-origin input по одному cutoff.

## Границы решения

Для перечисленных файлов before-origin selection/HP gate не пройден.
Закрытый numerical input не разрешён. Exact closed identity, полный
ex-ante origin universe, target-conditioned пропуски и feature clock
требуют отдельных доказательств даже после устранения указанных блокеров.
Filename search не исключает иных имён, старых commits, caches и дисков.
Новые модели не переобучались; закрытые компоненты не подменялись.

SOURCE_SEARCH_NOTE.md сохраняется как честная запись прежнего случайного
показа опубликованных агрегатов. Первичная записка LG не перечитывалась;
числа из неё здесь не воспроизводятся и не используются.

CHECK: `python3 -W error docs/plany/gibrid/source_alternative_anchor_review/check.py --check`
