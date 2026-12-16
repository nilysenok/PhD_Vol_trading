# Freeze-only review metadata caller screen839

**PASS для фиксации caller.** Реальные839inputs, rank на истории,
ответы, коэффициенты и fit не читались/неисполнялись. Выполнены только
primary --self-test и независимый metadata_check на искусственных
матрицах. Следующий исторический этап требует отдельного rootразрешения.

## Guards и отсутствие response/C decoding

Первое действие — preflight→guard(caller). Exact54allowlist обоих
INPUT838 иCONTROL838, frozen manifests/reviews и всеwholefileSHA
проверяются доnp.load. Вrun ровноодинnp.load: путьmetadataINPUT838.
Allowlist совпадает сmetadata838; r/Y/rho/beta/forecasts не извлекаются.
C берётся только какforecasts shape/dtype/arraySHA изsignedmanifest,
headindex2 иwholefileSHA. Ни Ccoefficients, ни forecastpayload не
декодируются. Rawfilebytes хешируются дляprovenance, это не arrayread.

Source/h/clock поля копируются целиком из подписанного838наборa с
arraySHA. Провереныh-anchor, joint s<v1<v5<v22<cut иpersonals/v
uniqueness. Новых source transforms, pools, max-age илиmaturity нет.
R1A/counts/weights/querymasks пересчитаны frozen838metadata и точно
сверены; train_common наследуется из уже независимо принятого838массива.
Следующий independentrealCHECK повторно сверитsource/rawpath/hclock.

## Rank и globalpotential

Центры mu/nu считаются только наgatheredACTIVE rows. Helmert basis,
fixed17weights/trueunionD иanchoredrankoperator — frozencore839.
Cold m<9 хранитявныеzeroH/NaNcenters/empty spectra иpotentialfalse;
это не утверждение, чтоzeroH являетсяorthonormalbasis дляfit.
NoncoldtechnicalSVDfailure не превращается в validfallback.

Все54rankfields иspectra сохраняются передglobalpotential. Gate требует
3/4 либо9/12 иouter/all6. MetadataCLI может завершитьсяexit0 при честно
отрицательномpotential: verdict.json тогда указывает
STOP_BEFORE_ALL_NEW_FITS_AND_QUALITY. Это завершённыйотрицательный
precontrol, неfitadmission. Будущийfitguard обязан проверить именно
подписанныйglobal_potential_passed ивсе6flags, не только общийCHECKPASS.
Никакихfit/predict/codec calls вrun нет.

## Независимая pure проверка

metadata_check PASS: асинхронныеm9/D42 иm17/D58, literaldesign65/81 и
121/153, своиmu/nu/H, truncatedcoefficientprojection противprimaryU
projection, anchoredrank16/32 иexactconfounding0. Сверенывсеspectra,
reference/tau; m8cold иglobalgate failure не обходятся. Fakeguard
останавливаетдоreader. AST подтвердилответо-свободныйallowlist и
отсутствиеsolver/predict/decoder; metadataCSV/JSON string.encode разрешён.
Первый ложныйASTSTOP наэтом.encode сохранён вSTOP_METADATA_AST0;
модель, пороги и primaryкод не менялись.

SHA256 caller:
`d0d0fd05c470ed68e7b5a35c3c55c251af0c61aaf4b2b64867b5f85f7c9d0715`.

Freeze-onlyPASS не устанавливаетglobalpotential наистории. Нет допуска
fit/currentquality/final; HYBRID_COMPATIBILITY_PENDING сохраняется.
