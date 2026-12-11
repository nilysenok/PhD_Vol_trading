# Передача: saved-counts, готово к ROOT CHECK

Незакрыто: личный ROOT CHECK и отдельный GO до реального
apply. Checker production не применял и не менял.

Личный CHECK:
`python3 -m pytest tests/diap/test_luchshij_saved_counts.py -q`
45 passed0.26s, exit0. Только fake documents/temp dirs.
Реальный source/packet/рынки checker не читал; стратегии,
R/V, DSR-формулы и старый generator не импортировались.

Сделано: независимая literal four-column fixture содержит
обе пары и все шесть строк N/DSR. Два inline DSR поля
получают ровно значения отбора cols2/3, без вычисления.
Источник claims копируется дословно. Три byte-scoped edit
и каждый неизменённый segment SHA/size проверены отдельным
сплайсом. Цифры/правила/тикеры/годы вне scope сохранены.
Missing/duplicate/unknown anchors/fields/markers, partial
таблицы и подмена плана/числа вне scope отвергаются.

CLI plan/verify/read-only check проверены на fake bytes.
Apply требует token и существующий пустой explicit OUT;
архив no-overwrite, исходный пакет и source сохраняются.
Conflict source/packet после архива до atomic replace
отвергается. Неудачный replace сохраняет старый packet
и архив; сбой completion после replace — новый packet
и оригинальный архив, check возвращает incomplete FAIL.
Автоматического rollback/repair нет, следы не стираются.

Проверены corruption архива/hash/inventory/plan/JSON,
включая duplicate keys, неизвестные поля и согласованно
подменённый result. Check не чинит и не пишет документы.
Production helper не менялся; новых дефектов не найдено.
Одна начальная syntax-ошибка Cyrillic bytes была только
в новом checker-тесте и исправлена до выполнения suite.

Операционная граница: lock координирует helper writers.
Произвольный внешний writer его не соблюдает; ROOT
держит source/packet стабильными в период apply.
Live SHA проверены до архива и дважды до os.replace;
filesystem CAS не обещается. Это раскрыто автором.

C106 metadata: только C105 status pending -> ROOT PASS
со ссылкой на c105_report.md; report maxwidth57.
Новый c106_evidence SHA:
9a613a573a07df66897bfaefb5c52ee6fcba3e835499856815398133d9087ded
В evidence изменены только fileentries report/GATES;
метрики/source49/results/числа не менялись.

Checkerwork G1–G4 закрыты4/4. G5 — личный ROOT CHECK/GO
перед production apply, остаётся внешним шагом.
Коммитов checker не делал. Требуемого решения владельца
нет: запись допускается только ранее объявленным ROOT GO.
