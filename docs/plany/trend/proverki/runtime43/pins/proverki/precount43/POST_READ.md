# Post-read review — сохранённый результат PRECOUNT43

Parent выполнил ровно один разрешённый data-only запуск, exit0.
Прочитан его result/result.json (SHA a506c35114ead4aa07c8bc9a20d9ce8e35ad3f9fa77f288709816b281a13913d)
и пустой run.log. Повторного чтения parquet или моделей мной не было.

Сохранённые evidence подтверждают механическую часть: три Arrow train
read до31.12.2021, fixed17 coverage,1882 complete quote days,
29 unknown adjacent intervals; raw/cash и календарная effective-rate
сверки exact, before/after source stat и frozen SHA exact. Rate3031
календарный день/866 выходных, report kr_diss не использован.
Это review предоставленного результата, а не второй независимый raw-data
прогон. Фактических новых data-only/parquet вызовов здесь ноль.

VTBR допускается в пределах прежнего денежного договора: существующий
unit evidence div_vtbr_popravka.md, разрешённый parent anchor2024,
один UNIT_FIX5000 до этой даты, один налог.87, точные old cash/gap
сверки на разрешённой разработке. Это условная приемлемость старых
единиц, не новая внешняя сертификация корпоративных действий.

IRAO пока нельзя объявить безопасным только по строке metadata applied.
В fastbt/data.py:load_ticker(corp=True) действительно применяется factor
к daily OHLC в памяти. Трендовая цепочка D3.read_hourly/build_market3
не вызывает этот путь и повторно corporate_actions не применяет.
Поэтому applied в общем файле не доказывает коррекцию именно H1,
который использует A. Старый fastbt_spec §1 описывает известный разрыв
18.12.2014→20.01.2015 и отдельно допускает его до старого WARMUP;
старый WARMUP не является доказательством безопасности нового TR17.

Возможная достаточная защита уже предусмотрена карточкой43: jump через
missing GLOBAL-day имеет invalid endpoint и не входит ни в одно полное
W-окно. Но агрегат IRAO missing18 не даёт точных дат. До фактического
bounded свидетельства нельзя считать доказанным, что именно опасная
граница исключена. Новой поправки×100/порога/outlier-filter не предлагаю.

Вердикт: mechanical evidence принято; единицы VTBR согласуются с old
contract; IRAO остаётся PENDING. Whole43 остаётся blocked, моделей0.
Следующий минимальный шаг — отдельное parent GO на один узкий data-only
H1 read по IRAO и контрольному global calendar, план IRAO_PLAN.md.
Никакого автоматического повторного precount/референса/TR/торгового smoke.

Scope note: при первоначальном текстовом rg по уже существующему
corporate_actions.csv вместе с IRAO/VTBR попала в вывод ещё одна строка
будущей non-price metadata MTSS2022. Она не анализировалась и не
используется в выводах; future bars/parquet не читались. Дальнейший
review использует только bounded corporate subset в результате parent.
