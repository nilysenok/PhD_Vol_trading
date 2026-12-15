"""Expected source list from published metadata only; never opens caches/S01."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DOCS=HERE.parents[2]
PUBLISHED=DOCS/'early_618'
A558=DOCS/'g006'/'parts'/'a558'/'sources.csv'
PAYLOAD={2016:'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f',
         2018:'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9'}
COMPRESSED={2016:'e16da42d5aae8506450b951524aa8721b0a93775e5a4f1b86ad55c87e5b2673c',
            2018:'af541c2081d8442b91881db3299019f4767d49a7470d73801be4da3a91d25c46'}
STREAM='29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7'


def expected_metadata():
    import pandas as pd
    # Projection skips all loss/rmse/mae fields. No historical numerical values.
    fields=['branch','block','h','rule','days','sha256']
    table=pd.read_csv(PUBLISHED/'ledger.csv',usecols=fields,dtype={'branch':str,'block':str,'rule':str,'sha256':str})
    if len(table)!=756:raise ValueError('published K621 ledger shape')
    storage=(PUBLISHED/'storage.txt').read_text().splitlines()[-1]
    if storage!=f'<f8 C 8625120 {STREAM}':raise ValueError('published stream digest')
    selected=table[table.h.eq(22)&table.rule.isin(('B','XP','T'))]
    if len(selected)!=54:raise ValueError('54 published metadata rows required')
    source=pd.read_csv(A558,usecols=['end','ticker','source_sha'],nrows=34,dtype=str)
    if set(source.end)!= {'2016-12-31','2018-12-31'} or source.groupby('end').size().tolist()!=[17,17]:
        raise ValueError('published early A558 metadata order/scope')
    return dict(version=1,status='PUBLISHED_METADATA_ONLY_NO_HISTORY',
                caches=[dict(end=end,path=f'g006/cache/K621_S01_{end}_{STREAM}.gz',
                             uncompressed_sha256=sha,compressed_sha256=COMPRESSED[end],
                             reason='owner published Git blob/diff verification c27a7c799')
                        for end,sha in PAYLOAD.items()],
                selected_matrices=selected[fields].to_dict('records'),
                normalized_S01=source.to_dict('records'),source_stream_sha256=STREAM)


if __name__=='__main__':
    target=HERE/'R17_EXPECTED_METADATA.json'
    with target.open('x') as f:json.dump(expected_metadata(),f,indent=2)
    print('published metadata only:54 matrices,34 normalized early hashes; cache/S01 unopened')
