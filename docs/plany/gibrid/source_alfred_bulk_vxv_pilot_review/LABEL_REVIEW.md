# VXV label-only correction — independent acknowledgement

PASS для checker-only исправления после сохранённого original STOP. Actual
GET200 получил282102HTML bytes; observed POST0. Сам STOP passed=false
не переписан и не превращён в успех; первоначальная preparation validation
с прежними codeSHA также не подменена.

Точная замена contract: только ожидаемый текст units option lin, Levels→Index.
Обратная единственная замена восстанавливает byteSHA original6b7c5552…;
payload() до/после побитово одинаков. Независимый BeautifulSoup разбор
сохранённого actualHTML подтверждает lin=Index, тот же POST action/method,
FULLsnapshot2 и csv/ZippedCSV. Старый checker действительно даёт прежний
label drift STOP, новый принимает эти же сохранённые bytes. Synthetic
соответствует actualIndex и дополнительно отвергает старуюLevels метку.
Никакие даты/окна/units code/mode/caps/ZIP/HTTP flow не изменены.

label_check.py, primary offline replay --check и primary synthetic под
-Werror PASS, socket.connect запрещён: новыхHTTP0/numeric0. Продолжение
POST в прежней anonymous session требует отдельной review/freeze/root grant;
эта подпись сама его не разрешает. Source/model/predictor/final false.

Exact label proof SHA256:

- contract.py: `c596969002916dbafeead3a64549ff591a38a3619d7112fd5cdc064f3abb69e7`
- synthetic.py: `df0f62ce8cc1aa45a40a25156a71530355d09e9c1ec9e1aa3f006ca9bb6f2ef5`
- originalSTOP: `079cd7f9ff92b020700fb742a990b5866145c3274fad76fbcd6cedadf2774db8`
- actualHTML: `837a33bd230356b3cb4a45f9f1eed95621ffdeab27636ed9d1601064e580abf0`
