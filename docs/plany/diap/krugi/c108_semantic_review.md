# C108 — независимый смысловой аудит

Вердикт для текущего draft SHA256
`305267a48364f77bdcac833bc64e3d63a8b9dbd95fedc9c1790406fd892115e6`:
**semantic GO, G1–G4 PASS**. Первоначальный6a362e… получил NO-GO
по B1; выполнен узкий повторный просмотр исправленных фрагментов.
Прочитаны только этот draft, финальный C107/research note и разрешённые
определения C105/C106. Старые C108, результаты, actualN, цены, V, код
и тесты не читались. M_A962abc97f/source/proof не менялись.

**B1 CLOSED — общий годовой API.** Текущий текст явно принимает
caller years; years=None берёт наблюдённые calendar years>=2015,
включая synthetic2022+, с label_end<01.01.Y и entry-year snapshots
для любого года. Fake2022 purge/snapshot fixture обязателен.
Только bounded R producer задаёт2015…2021/70fits и конец30.12.2021.
Новых реальных данных/годов/V API это не разрешает.

M1 размерностно корректен: z=UNITEXCESS/a, fcost=.001/a — известный
cost context, не вторая комиссия. Exact predicate возвращает номинальный
postcost margin, не порог в нормированной цели. Это меняет вес ошибки
малых a; не доказывает премию или прогноз риска.

M2 правильно разделяет nominal N после fees/DPS и D=Σe*calendar-days.
Ставка — previous-calendar-date effective annual fraction; отсутствие
её значения блокирует score, не отбирает training labels. Множитель
36500 корректен для ticks1e−8, duration1e−6 day и rate bps. Quantized
action отличается от raw-rate display; draft честно разделяет их.
TRUE RF основной книги не округляется и не заменяется projection.

M3 сохраняет общий original entry, sunk fee и историю. KEEP — fixed
passive policy, EXIT — next open; оба до KEEP exit-date включительно.
e=max(mean_allbars|x|,prevx) требует полного exit-day context: RF нельзя
вычитать пропорционально часам. Closed teacher-date+1/strict annual
purge, пассивный независимый pool и frozen entry-year models причинны.
Это myopic paired stopping, отличается от backward105 и rank107;
не равно optimal continuation и не новая независимая премия.

Support1000 papers/1000 nodes разделён, correlated nodes не названы iid;
no-fit/undefined и financialERROR различены. 29nodes/ACCEPT paper и70
bounded annualfits — аналитические пределы, не фактические counts/ETA.
Оценка стоимости требует отдельной synthetic feasibility до R.
Noσ, fixed bins/trees, unchanged financial contract/targets/gates сохранены.
LTR GLOBALdate для N/D, product-then-add D и
Aentry:=original signal A* теперь явно закреплены; новых параметров нет.

Воспроизводимые арифметические примеры без данных:

- M1: a=1/64,F=9600000 даёт equality F*a=150000: входа нет;
  F=9600001 даёт вход.
- M2: FN=160000,FD=1000000,r_bps=365 даёт exact equality margin:
  входа нет; FN=160001 даёт вход.
- CONT carry-day: prevx=1 => e_EXIT=e_KEEP=1 даже при EXIT на первом
  open; почасовой RF shortcut расходится с контрактом.

Далее отдельные prereg/synthetic и root execution GO.
Этот аудит не разрешает код, R/V или authority.
