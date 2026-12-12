# Пакет H37_G

Запуск: python3 -m models_v2.gl3v.gibrid.paket_h37
Проверка: та же команда с --check.
Стандартные файлы стратегий и суммы:
python3 -m models_v2.gl3v.gibrid.paket_h37_assets --check

Определение и ограничения — PRILOZHENIE.md. Результат —
OTCHET.md. SOURCE_MANIFEST.csv фиксирует уже открытые
исходные прогнозы круга37, новые модели не обучаются.

В data/regen/gl3v_gibrid/paket/H37_G находятся:
H37_G_{full,T2019,extended}_h*.parquet — полные строки,
веса и вклады в уровень прогноза;
SIGMA_H37_G_{period}_h*.parquet — f и sigma=sqrt(f),
без годового масштаба;
SIGMA_H37_G_h*.parquet — полный период до03.02.2026;
UREZ_H37_G_h*.parquet — часть этого ряда за2017–2025;
SHA256SUMS.txt — контрольные суммы всех parquet пакета.

Дата date — дата известного прогноза; tp — только дата
проверяемой цели. Файлы теста2019 используют отдельные
замороженные прогоны, а не срез full за тот же год.
Вклад в прогноз не трактуется как вклад в QLIKE.
