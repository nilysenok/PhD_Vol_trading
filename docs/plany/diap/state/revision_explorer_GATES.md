# Исследователь результатов R

G1 CHECK статический аудит генератора. EXPECT вход только через
две утверждённые функции, без торговых и статистических расчётов.
EVIDENCE pending.
G2 CHECK python3 docs/plany/diap/krugi/revision_explorer.py
EXPECT 141 центр, 135 статистических строк, отдельные рамки,
сопоставление ID, гейты и источники. EVIDENCE pending.
G3 CHECK node --check для встроенного скрипта и прогоны выбора.
EXPECT локальная автономная навигация, четыре оси, 141 карточка,
граница из готовых множеств. EVIDENCE pending.

Уточнение до проверки JS. node отсутствует, osascript -l JavaScript
на этом Mac исполняет JavaScriptCore. Заменить node --check
компиляцией и исполнением через JavaScriptCore на макете DOM.
Это проверка логики без визуального осмотра в браузере.

G1 EVIDENCE PASS. Только check() и verified(), проекция из
срезов all отдельно для каждой рамки и стратегии. Точки
с нулевой экспозицией и C109 доступны через список отдельно.
Четырёхмерная принадлежность читается из frontIDs.
G2 EVIDENCE PASS. 78641 0.0, R 141 stats 135. Каждая
подпись класса и ссылка на источник проверены при генерации.
Ограничение сравнения входов A и B проверено по differences.
G3 EVIDENCE PASS. Первая попытка на JavaScriptCore встретила
глобальный псевдоним $ среды автоматизации. Хелпер переименован
в el. Повторный запуск дал PASS 141 cards 1692 views.
Это исполнение на макете DOM, визуальный вид браузера не проверен.
Повтор из корня ветки

```sh
set -o pipefail; cd docs/plany/diap; python3 - <<'PY' | osascript -l JavaScript
from pathlib import Path
src=Path('krugi/revision_explorer.html').read_text()
assert 'http:' not in src and 'https:' not in src
print("""const elements={};const document={getElementById(id){if(!elements[id])elements[id]={value:({window:'full',family:'S5'})[id]};return elements[id]}};""")
print(src.split('<script>')[1].split('</script>')[0])
print("""let seen=new Set(),cases=0;
for(const w of ['unit','c103','full'])for(const family of ['S5','S6']){
 el('window').value=w;el('family').value=family;reset();
 for(const k of chosen()){
   seen.add(k);
   for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(i!==j){
      el('x').value=String(i);el('y').value=String(j);select(k);
      const all=el('card').innerHTML+el('plot').innerHTML;
      if(/NaN|undefined|Infinity/.test(all)||!all.includes(k)||!all.includes('Открыть отчёт'))throw Error(k);
      cases++;
   }
 }
}
if(seen.size!==141)throw Error('missing');'PASS '+seen.size+' cards '+cases+' views'""")
PY
```
