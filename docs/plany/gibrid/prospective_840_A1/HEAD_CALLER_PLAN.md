# Separate HEAD caller, preparation only

Математика К843 v2 и process77 lock НЕ меняются. Actual HEAD_READ_AUTH=false;
не было actual HEAD fit, новых label reads, quality или final access.

1. Entry a1_fit840.py вызывает сначала base('head') из frozen process guard.
   Он требует отдельный HEAD grant; затем новый a1_head_guard840 сверяет
   HEAD_CALLER_CODE_LOCK, его SHA в HEAD auth и новом независимом review,
   exact independent process_validation и frozen input manifest. Требуются
   potential6/6 и все54 process/native whole hashes до np.load/label readers.
   Base process grant/intent и readonly replay остаются неизменными.

2. Дополнительные поля будущего HEAD auth/review:
   head_caller_code_lock_sha256; process_independent_review path;
   process_independent_review_sha256. HEAD auth read_allowed и
   head_fit_allowed станут true только по отдельному root решению после
   process verification. quality/final/closed_retrain остаются false.
   Original static false review не менять; actual authorization review новый.

3. ROOT/early_840_A1 — отдельный пустой output. Exclusive RUN_INTENT.json
   создаётся до первого label read/fit. Повтор с неполным output запрещён;
   --check требует complete manifest54 и тот же intent. Нет удаления попытки.

4. Только warm refs train_key/row/i для active take. Проверить h,branch,cut,
   s/v/L_J exact join, joint v22<cut и v22<=origin-quarter-end, old mask19.
   Только после этого прочитать Y_h на выбранных индексах и r=Y_h/LJ_h.
   Outer source запрещён, даже если его Y уже лежит в workspace NPZ.
   Нет h1 broadcast, фиктивного r=1, clipping/floor/знака по outcomes.

5. C/H/S fit Decimal40 из frozen ordinary839. C_ONLY — только C minimum,
   H/S не fitted и не имеют выдуманных сертификатов. K — samefit S при
   x_S=0, C_ONLY четыре строки побитовоC. Cold — L_J без target read/fit.
   Exact coefficients сохраняются canonical codec839 strings precision40;
   query использует явную float64 projection, не второй certified optimum.

6. Civil L_J берётся только из собственного verified DEV issued ledger,
   fixed17/current origin/h/version; whole SHA связывается с native manifest.
   Никакого legacy/closed oracle input. Civil kernelfeatures вычисляются из
   сохранённых as-issued μ. Native export — проекция единственного civil
   выпуска; отдельная native formula сверяется absolute AND relative<=1e-11.
   Ни одна extra civil строка не оценивается метриками.

7. Выход54 NPZ: coefficients/certificates/fittedflags/policy, active mature
   fit_Y/r/LJ/take, native и civil C/H/S/K, eta/cap/source/input hashes,
   actual support. Все строки и fallback сохраняются. Только support6/6;
   current native Y, QLIKE/RMSE/MAE/DM и final labels не читаются.
   Следующий scorer требует независимых minima/forecasts/support и root freeze.

Pure CHECK:
`python3 -W error -m docs.plany.gibrid.prospective_840_A1.head_synthetic`
`python3 -W error -m docs.plany.gibrid.prospective_840_A1.head_guard_synthetic`
Defaultfalse preflight: `python3 -W error -m models_v2.gl3v.gibrid.a1_fit840 --preflight`.
Actual --run/--check пока запрещены, никакие process77/math файлы не менялись.
