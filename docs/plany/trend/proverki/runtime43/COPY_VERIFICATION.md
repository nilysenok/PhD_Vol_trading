# Побайтная сверка архива runtime43

Выполнены 41 cmp и 41 сверка SHA256: все exit0/совпали.
Карта всех исходников, архивных имён и полных SHA —
[COPY_MANIFEST.json](COPY_MANIFEST.json). Модели и checker повторно
не запускались: здесь только чтение файлов, копирование и cmp/hash.

20 файлов — runtime plan/runner/body/manifest, три acceptance,
review+JSON, static checker+parent static log, три result/receipt/log.
Ещё три файла — фактические stage reads.jsonl с Arrow-границами.
18 файлов — exact manifest final_doc_evidence pins.

Для 39 текущих файлов выполнялись cmp source archive и shasum.
Два исторических файла уже отличаются в рабочей копии:
PEREDACHA.md и ZHURNAL.md. Для них взяты blobs из git4bc3ee561,
строго совпавшие с final_doc_evidence. Выполнены cmp с git show
и сверка SHA, актуальные документы не перезаписывались.

Пример команд сверки исторических документов:

```sh
git show 4bc3ee561:docs/plany/trend/PEREDACHA.md \
  | shasum -a 256
git show 4bc3ee561:docs/plany/trend/ZHURNAL.md \
  | shasum -a 256
```

Manifest исторически содержит pending-текст до первого GO.
Review также предшествует реальным stages и не изменён задним
числом. Их позднейшее фактическое исполнение доказывают отдельные
три result/terminal_state/run.log, а не правка прежнего вердикта.
Runtime runner/body/checker — exact snapshots, сохраняют TMP-пути;
они не установлены как CLI конвейера и не получают нового GO.
