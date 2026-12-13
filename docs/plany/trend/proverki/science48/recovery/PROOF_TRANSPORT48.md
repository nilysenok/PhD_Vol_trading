# Перенос исторических proof:14 canonical и5 routing

Исходный PROTOCOL48_RESUME с SHA51ba66… не меняется. Это уточнение
существующего точного aliases-механизма, не новый формат или ослабление
SOURCE checks. Цели/параметры/деньги/счётчики остаются прежними.

До записи12 исходников в ROOT сохранить побайтные beforeimages пяти
изменяемых routing-файлов: cel_bd, cel_cmdlate, cel_sel25, cel_vorota,
cel_wrt. Их текущие oldSHA совпадают с MF50db.frozen и FILES.before;
проверенные копии уже существуют в /tmp/trend48_impl/before. Перед ROOT
write они должны войти в постоянный proof-пакет, не зависеть от жизни TMP.

К14 canonical aliases добавляются ровно5 oldlogicalROOT→immutablebefore.
Currentlogicalprivate12 отдельно связываются с12 установленными исходниками
по их новым SHA. Это разные логические идентичности. Каждый перенос — один
точный шаг и проверка SHA; broad prefix rename, пропуск hash или каскад
currentprivate→newROOT→oldbefore запрещены. Source data/native containment
проверяется отдельно и не снимается этими source-proof aliases.

Один ROOT routing-файл не обязан оставаться oldcode после integration.
Его исторические байты проверяются в beforeimage, а новый исполняемый
код — отдельно по newFILES.after. Оба stageMF описывают код во время своих
запусков; нельзя заявлять live frozen exact старого кода после SOURCE writes.
Old terminal=false и его frozen_at_failure=true остаются историческими.

Существующие _path/_pin, oldMF проверка и source_graph уже используют
точные aliases. Whole public validate_composite48 на физических synthetic
proof прошёл: plan сохранял14 canonical aliases, outcome добавил ROOT5
и currentprivate12; после ROOT5 writes проверка приняла byteexact snapshots,
а tamper beforeimage отвергла. Нет новой SOURCE правки для этого переноса.
Независимый whole own-C.load проверил тот же перенос отдельно.

SOURCEce45 peer8ee, routing assessmenta721 и whole own peer c2b881 —
фактические доказательства. Реальных рынков/показателей/native данных этот
transport тест не читал, финансовых моделей не запускал. Финальный runtime
и integration обязаны сохранить эти точные mappings и after/before SHA.


cel_bd.py
oldSHA e4ecdbf1071298336383464998d2261ad21998de880c4fbd13f39d6e21545307
newSHA 4f4bb0ee0656b64686866bc12b41814df111bcef3d60763f54253ec2b759e8d9

cel_cmdlate.py
oldSHA 04f7e9fe5383cf02af8aae0d00618468918c3a2b9d55df0ae8c7c1957e714298
newSHA 4c7147e3b924005c5f54f06fabdf4e8200548defc037719d0ba6831950bf7b05

cel_sel25.py
oldSHA 89ea64a4703717055112d8a7458cb98aef11fc9b81c3860d33e4cce867ab9cb8
newSHA 0df2e83f174281c962ed280e58b8d57f48b4f0b8db446747336df76268180594

cel_vorota.py
oldSHA 6c39c54f2c75632fab147aaf57e1bb2ac90ff9928fcd0075abc0891a71682017
newSHA 0db1cbaf58a289f1c70197bc9784a2d44bf5c41277292a7b5fe58293c5ce9368

cel_wrt.py
oldSHA c228b8627fe70271d99715b7e8aee4ca2311570603c1acbf92f9febd02dcc287
newSHA 05a1643a2670d3179d7b0fbe1d1db10604ad1a1b0fae5aff2b1278a3f44558d7

