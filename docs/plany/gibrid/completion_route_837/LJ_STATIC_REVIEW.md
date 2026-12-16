# Независимые замечания к LJ_DEPENDENCY: только исходники

Граф own L_J без early H152 концептуально возможен. Готового exact
production runner нет; LJ_DEPENDENCY это различает правильно.
Прочитаны только исходники, модельные modules не импортировались,
final/raw panels и исторические прогнозные values не читались.

## Критические точности для квалификации

- XP не просто переносит последний фильтр через границы. В
  revisions596.trajectory параметры fit(train date<cut) переоцениваются
  на каждом cut; затем весь путь начиная с первых22 наблюдений
  воспроизводится заново с новыми параметрами. Внутри блока состояние
  обновляется причинно при фиксированных параметрах. Простое carry
  последнего state предыдущего cut обычно даст другую XP.
- Initial path starts, missing/zero/IRAO update и h+1 logmean должны
  совпасть с оригиналом; замена на generic state-space API не exact.
- T0 teacher archive содержит собственные XP эпохи выдачи. L_J archive
  содержит собственный T0 эпохи выдачи. Нельзя на новом cut пересчитать
  прошлые denominator/ratios под новым XP/T0 или нормировать старые
  raw designs в их прежних fit-нормировках вместо актуального правила.
  Хранить teacher forecast, origin cut, maturity и raw design явно.
- screen816/819 добавляют архив только после квартала. Targets за концом
  исходного квартала не попадают в архив вообще: это не общий pending
  queue, который позже дозревает. Архив нового runner обязан повторить
  этот discard контракт либо изменение регистрируется как новый метод.
  Годовой внешний блок в архив не добавляется.
- Forecast support и training masks не одно. Воспроизвести eligibility,
  residual contrasts и cold fallback, включая соседние координаты,
  хотя они не входят в выбранный L_J design. Иначе получатся те же
  коэффициенты на другой поддержке, что не является exact копией.
- screen816 читает early815 support и early801 hashes; screen819 читает
  teacher book T0, cache621 parents и support hash. Это проверочные
  зависимости существующего dev runner, а не доказанная независимость
  исполняемого production. Их нельзя просто убрать: заменить собственной
  dev-equivalence квалификацией до final и сохранить инварианты.
- screen616 имеет quarters2014Q4..yr−1Q4, затем один внешнийyear;
  production T2019 должен восстановить ту же учительскую историю до2019.
  Для многолетнего full нет однозначного продолжения: зафиксировать
  bootstrap, квартальные/годовые cuts, refit-state schedule, допустимое
  пополнение teacher/source архивов и порядок выдача→label→append.

## Требуемое доказательство exact own production

Самостоятельный минимальный runner от S01 должен на dev воспроизвести
все B/XP/T0/L_J прогнозы, teacher archive membership/ratios, raw designs,
normalizers, states, support и fallback. Финальный source/checkpoint
manifest включает каждый cut и hashes архивов. State-reset/replay и
teacher-archive mismatch проверять отдельно от совпадения итоговой loss.
Независимый физический prefix test нужен на границах, в середине блока,
после пропуска и вокруг IRAO; два крайних утра полезны, но не закрывают
все ошибки фильтра. Closed benchmark подключается только к evaluation.

Таким образом ранний H152 не является математическим prerequisite,
но нельзя считать own L_J production точной, пока эти проверки не
сделаны. Эта записка не разрешает открывать full/test2019/OOS.
