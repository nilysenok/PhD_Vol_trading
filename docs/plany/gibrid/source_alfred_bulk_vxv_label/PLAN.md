# VXV: offline units-label correction, POST не разрешён

Исходный GET200 HTML282102B и false download_metadata остаются неизменными.
Сохранённые input_bindings связывают их SHA и pre-fix contract SHA.
Main form отличается от VIX только label исходного units code:
VXV form[units]=lin → Index, тогда как VIX форма показывает Levels.
Output2 All Observations и csv Zipped CSV совпадают без изменений.

Узкая правка expected label только в VXV contract; payload/units code,
series/dates/window и transport неизменны. Synthetic принимает Index,
отвергает Levels/неверные output labels; offline replay проверяет тот же
HTML и сохраняет label_metadata.json, не переписывая исходный STOP.
Ни quote values, ни CSV rows, ни новая сеть не читались.

Повторять GET запрещено. Возможное продолжение штатного POST в прежней
анонимной session требует отдельного review/rootgo и сохранённой cookie
jar; автоматического resume здесь нет. Численный source/model допуск false.
