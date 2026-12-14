# Независимый контроль учёта Т-011

G1 Сохранённые решения, ограниченный TRAIN и собственная денежная формула.
CHECK: python3 docs/plany/trend/t011/account_audit/check.py
EXPECT: все найденные R*/NN*.npz проверены из TAPE book=S3h/day<=30.12.2021; без импортов торгового кода, RAW и моделей.
EVIDENCE: actual30255/fb3536 exit0; автоматически найдены15 сохранённых решений51–55 (55появился параллельно), ограниченный TAPE bookS3h/day<=30Dec2021. Новые модели/RAW/MAIN не запускались.

G2 Дневные pos/g_close/g_next/cost/entries/scale и завершённые позиции.
CHECK: python3 docs/plany/trend/t011/account_audit/check.py
EXPECT: совпадение дневных столбцов<=1e−10, exactkeys; счёт/лучшиеceil5% завершённых фаз сверены с detail при наличии; открытые фазы отдельно.
EVIDENCE: actualfb3536 exit0;15/15 exactdailykeys, maxerror8.326672684688674e−17. Для всех15 есть detail: completed/open/top_n совпали точно, closed/top net<=1e−8; собственное суммирование net по фазам восстанавливает весь денежный ряд.

G3 Ограничения и неизменность.
CHECK: python3 docs/plany/trend/t011/account_audit/check.py
EXPECT: исходныеNPZ/parquet не изменены; S4TRAIN архив проверен по сохранённой контрольной копии при наличии; запись толькоaccount_audit/, git/newmodels0. Веса заданы, сигнальная логика не реконструируется.
EVIDENCE: actualfb3536 exit0; всеNPZ/parquetSHA до/после совпали, S4TRAIN archive value-exact accepted копии. RESULT SHA1d8eef2c154c65143acf62a32c06102c9c50ec15596ecf7ee93b54981acf851a. Толькоaccount_audit/ запись; источник сигналов заданNPZ, его причинность не сертифицирована.
