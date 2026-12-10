# S5/1734: архитектурный вердикт подготовки

GO следующему кодовому/R-only листу по frozen-engine пути.
NO-GO текущему CLI с несовпадающим sha и одному R-proof как
основанию обхода. Устойчивость уже поручена владельцем;
нового вопроса ему не требуется. V сейчас не разрешён этим аудитом.

## Конкретное восстановление без обхода guard

Найден git commit:
`675b014c58c5843ed1e50a19c22d2a11abac2409`.
Путь: `scripts/diap/c.py` и30файлов `c_*.py` этого дерева.
По git blobs воспроизведён алгоритм D.sha_koda, не исполнение:
SHA256 от отсортированных `stem:SHA256(blob)`, разделённых LF,
без конечного LF:
`808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8`.
Он полностью совпал с прочитанными только метаданными строки1734
и открытия39: hash базы `d25323b9e92b479c`.
SHA того же списка31строки С конечным LF:
`42763c8d1064c5e987c18831e925414ef5adb6a09ec1521e52397fa2d17216da`.

Static/literal-lazy imports добавляют локальный
`scripts/diap/luchshij_c_peresch.py`, SHA256:
`6de1661c7da917bc9869134754b60ff6618ba4c83a887726999649e0a6b0f764`.
Замыкание32путей, SHA256(sorted `path:blobsha`, LF без final LF):
`d5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88`.
Это кодовый snapshot; окружение/новая CLI-оболочка фиксируются отдельно.
Рабочее дерево не восстанавливалось/не менялось.

## Что R-proof доказывает

Совпадение R/R1/R2/меры подтверждает регрессию на разработке,
не равенство V и не неизменность старого открытия. Контрпример:
код меняет позиции лишь при date>=2022; R совпадает, V различается.
Причинность этот контрпример не исключает. Текущий _proverit
обязан продолжать отвергать несовпадающий sha. Ветка peresch
разрешает лишь соседей выхода и не закрывает все21.

## Предусловия следующего исполнителя

1. Создать изолированный frozen runtime из найденного дерева,
   без checkout/restore текущего движка. Зафиксировать31файл,
   полное runtime/import-замыкание, версии библиотек и реальные
   module paths; исключить примесь текущих c_* через sys.path/cache.
2. Чистым расширением генератора вне enginehash получить ровно
   предзаданные15+6описаний/хэшей. Проверить старым normalizer,
   размер0,74/K20 и отсутствие иных изменений; никак не выбирать по R.
3. Пройти R-only базу/21соседа и независимый денежный/causal audit.
   Несходство старой базы — расследование, не правка открытия.
   C103 normalization/fullraw/cut сюда автоматически не переносить.
4. Вне enginehash нужен НОВЫЙ fail-closed manifest-validator.
   Manifest связывает opening39/1734, canonical base+21полныхop,
   полный engineSHA, wrapper/runtime/source closure, input provenance,
   окна, R-proof, независимый вердикт и подпись дирижёра.
   Простая строка propuska_ustoj.csv этой связи не обеспечивает.
5. Не monkeypatch _proverit/D.sha_koda/ворота, не подменять sha
   реестра/открытия. Старый guard проходит естественно полнымSHA.
   Новые проверки wrapper добавляют ограничения, не заменяют guard.
6. До V: commit manifest/пропуска и ВСЕХ21замков, проверка SHA
   после commit, отрицательные тесты каждой подмены/ошибкиcommit.
   Обычный D.vorota, канонические замки/учёт и прежняя граница
   03.02.2026 сохраняются; отложенные наблюдения не читаются.
7. Каждая попытка/ошибка/нейтральный сосед сохраняется долговечно;
   прерывание оставляет замки и partial evidence, не разрешает
   автоматический повтор/снятие. Итог21просмотр, не21открытие.

Если frozen runtime не проходит независимые проверки, работа
останавливается до названной причины. Compatibility нового кода
требует отдельного явного контракта; R-согласие не его замена.

Гейты3из3. V-бары/метрики, стратегии, engine/guard не тронуты.

Чистый CHECK git-кода из корня (не исполнение движка):

```python
import ast, hashlib, subprocess
rev='675b014c58c5843ed1e50a19c22d2a11abac2409'
def git(*a):
    return subprocess.check_output(['git',*a])
def blob(p):
    return git('show',rev+':scripts/diap/'+p+'.py')
tree=ast.parse(blob('c_dannye'))
required=next(ast.literal_eval(n.value) for n in tree.body
    if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name)
    and t.id=='FAJLY_SCHETA' for t in n.targets))
paths=git('ls-tree','-r','--name-only',rev,'scripts/diap').decode().splitlines()
names=set(required)|{p.rsplit('/',1)[1][:-3] for p in paths
    if p.startswith('scripts/diap/c_') and p.endswith('.py')}
parts=[n+':'+hashlib.sha256(blob(n)).hexdigest() for n in sorted(names)]
actual=hashlib.sha256('\n'.join(parts).encode()).hexdigest()
assert len(parts)==31
assert actual=='808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8'
print('PASS frozen engine SHA',actual)
```
