# Две разрешённые адаптации, исполнение HOLD

Root разрешил только две адаптации после GREEN_ATTEMPT1, до повторного запуска.

1. controlled_allocator: scores spy принимает optional level mask, требует
   shape17 и allTrue в обычном синтетическом fixture. Возвращаемый rank и все
   экономические assertions сохранены. Старый файл phase_rank_before_unit_adapter.py
   SHAa5a192e3be3070bb2f97518d850fb87294e919dc853a1642be6848e5c1b9bd10;
   новый SHAe44a8196ca213a139ab51f570c00dc8241649ee0d844cb0f9dc39e549f13d444.
2. Ledger STOP fixture: object() заменён на synthetic_market с явным
   development mode и известной синтетической нулевой rate. Loader не вызван.
   started-before-model/blocked/whole-grid STOP assertions сохранены.
   Старый ledger_before_development_adapter.py
   SHAb0eb44aff500bb07b0dfff398b7c3e178da1031e22d8ff1e699845f33ecd86c9;
   новый SHA7d503fe832895e73304e06dddcd64c75deef9493ace903cd672ee438967bd226.

Пять pair_ok ожиданий не менялись: требуется отдельное решение после peer review.
Peer read-only классифицировал все пять как недоступные future/current endpoints,
а не штатный недостаток истории. Новый запуск до решения parent запрещён.
Production12/source/ROOT не менялись. Полный GREEN по-прежнему не заявлен.
