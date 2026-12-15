"""Only projected identifiers enter this module."""
from collections import Counter
import csv,io
from projector import ProjectionError,line


def roster(projected,strict=True):
    reader=csv.reader(io.StringIO(projected.decode('utf-8'),newline=''),strict=True)
    if next(reader,None)!=['n','pravilo']:raise ProjectionError('ProjectionSchema',0)
    pairs=[];seen=set();duplicates=0;records=0
    for records,row in enumerate(reader,1):
        if len(row)!=2:raise ProjectionError('ProjectionColumnCount',records)
        n,name=row
        if not n or any(c not in '0123456789' for c in n):raise ProjectionError('IdentifierType',records)
        value=int(n)
        if not 150<=value<=500:raise ProjectionError('IdentifierRange',records)
        if not name:raise ProjectionError('EmptyRule',records)
        pair=(value,name)
        if pair in seen:duplicates+=1;continue
        seen.add(pair);pairs.append(pair)
    if strict:
        counts=Counter(n for n,_ in pairs)
        if len(pairs)!=1053:raise ProjectionError('UniqueCoverage',records)
        if set(counts)!=set(range(150,501)) or any(counts[n]!=3 for n in counts):
            raise ProjectionError('PerIdentifierCoverage',records)
    canonical=b'ordinal,n,pravilo\n'+b''.join(line((i,n,name)) for i,(n,name) in enumerate(pairs))
    return canonical,dict(source_records=records,unique_pairs=len(pairs),duplicate_pairs=duplicates,
                          order='stable first occurrence; ordinal from zero')
