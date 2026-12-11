# C107: реализация и независимое воспроизведение

Governing task: поручение root после предзаписи31b48f2ba.
Гипотезы/параметры/численные правила: kartochki/C107.md.
Semantic review: krugi/c107_semantic_review.md. Старый
C107s_setka_razrabotka.md относится к C95, не к этому кругу.
Не искать текущую задачу wildcard-поиском C107*.

Автор: c102_author. Только новые krugi/c107_*.py, исключая
c107_independent*.py и checker helpers; author GATES.
Проверяющий: c107_semantic. Собственные c107_independent*.py,
checker fixtures/helpers, tests/diap/test_c107_research.py,
check GATES/verdict/proof. До новых файлов согласовать точный
API/ownership с другой ролью; автор тестов не пишет/не меняет.
Root сам перезапускает финальные CHECK и коммитит.

1. Только собственный worktree gl3-v-diap. Main/gl3-v/чужие
копии не писать. Исходные данные не менять, B/C/D и текст
диссертации не трогать. История107/realfit/markets пока0.
Нельзя читать V/2022+market/holdout/razbor. Отложенная
02.03–10.11.2026 закрыта всегда.

2. Только pure code и synthetic fixtures до отдельного GO.
Не менять frozen105/source proofs; два его R-run работают.
C106 чужие файлы не менять. Общие bounded ETL/money helpers
разрешены как явно объявленная shared boundary с полным
source closure и неизменными SHA. Никакого shared author fit
или author positions в независимых результатах.

3. Все6 центров, fixed annual pool/support/labels/clock из
карточки. UNIT EXCESS teacher точно n−e*s, а не RF внутри I.
Полные overlapping paper ledgers изолированы от real books.
Независимые matched full-reference vs compact-window fixtures
и P-minusbenchmark algebra обязательны до реальных labels.
Integer bins/splits/gain/ties/leaf updates/predictions/actions
совпадают точно. Финансовая книга не округляется.

4. Independent implementation самостоятельно считает модели,
features/purge/scores/actions/execution/book и reducers.
Known-answer все6 центров, nofit/2014/snapshot/midnight/div/
nextfill/gaps/caps/rank ties/overflow/round-even и prefix
mutation tests. Forecast σ/variance/quantile-risk запрещён;
наблюдённый прошлый ATR только scale/известные барьеры.

5. Production RUN должен быть реализован у ОБЕИХ ролей до
первого author historical RUN: 8 fixed callbacks/14 views,
durable START before callback, one terminal, failures saved,
нет hidden retry. Полные исходные/денежные/модельные следы
и immutable inventory. Saved-only CHECK без рынков/fit;
missing/partial/resealed semantically invalid evidence FAIL.
Проверяющий сохраняет своё до сравнения, author unavailable
означает DEFERRED, а не повтор истории или потерю outputs.

6. Файлы<=500 строк, функции<=60. Prefix arrays/histogram
реализации вместо per-bar pandas nesting. Размер actual pool
не смотреть до разрешённой истории. Только синтетическая
оценка реализуемости до R; научные параметры после R не
сокращать из-за результата/времени. Не вводить новый
владельческий таймбокс; цель продолжает действовать.

7. До финального sourcefreeze согласовать полный перечень
code/tests/contracts/hash inputs в synthetic proof. После
freeze сообщить точную CHECK-команду; root повторяет её
на неизменных файлах. Лишь после PASS+коммита отдельный
ROOT_GO разрешит развитие <=30.12.2021. Primaryfailed
центрам соседей/ablations не запускать. Никакого V-go здесь.

Статус: implementation/synthetic permitted; historical NO-GO.
