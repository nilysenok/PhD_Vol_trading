"""Less informative finite-only certificate; never full raw-state equivalence."""
from datetime import date
from decimal import Decimal,InvalidOperation
from ..source_alfred_bulk_parity.metadata import inspect,need,ParityStop
from ..source_alfred_bulk_parity.parity import raw_rows,solo_raw
from .state import selected_state

POLICY='FINITE_STATE_EQUIVALENCE_LAST_KNOWN_FINITE_21D'

def compare(blob,schema,bindings,reference_bodies,number=Decimal):
    metadata=inspect(blob,schema)
    need(len(bindings)==len(schema.vintages) and {b['vintage'] for b in bindings}==set(schema.vintages),'complete exact references')
    # ALL identities and raw geometry before Decimal; no daily expansion/fill.
    raw=raw_rows(metadata['data_remainder'],schema.delimiter,1+len(schema.vintages),schema.window_start,schema.window_end)
    columns=metadata['vintage_order']
    for d,values in raw.items():
        for vintage,value in zip(columns,values):
            if str(d)>vintage and value not in schema.missing:
                raise ParityStop('future cell not provider missing',dict(stage='FUTURE_CELL_MISSING_TOKEN_GATE',observation_date=str(d),vintage=vintage))
    references={}
    for b in bindings:
        need(b['body'] in reference_bodies,'missing complete reference body')
        references[b['vintage']]=solo_raw(b,reference_bodies[b['body']],schema)
    projected={};traces=[]
    for b in bindings:
        v=b['vintage'];start=b['observation_start'];end=b['observation_end']
        need(schema.window_start<=start<=end<=schema.window_end,'reference beyond bulk window')
        bulk={d:values[columns.index(v)] for d,values in raw.items() if start<=str(d)<=end}
        solo={d:values[0] for d,values in references[v].items()}
        # Raw finite DATE SET is decidable without parsing values.
        bulk_dates={d for d,x in bulk.items() if x not in schema.missing}
        solo_dates={d for d,x in solo.items() if x not in schema.missing}
        for d in sorted(set(bulk)|set(solo)):
            def status(rows):
                if d not in rows:return dict(status='ABSENT_ROW')
                if rows[d] in schema.missing:return dict(status='CELL_MISSING_TOKEN',raw_token=rows[d])
                return dict(status='PRESENT_NUMERIC_CANDIDATE')
            bs=status(bulk);ss=status(solo)
            if bs['status']!='PRESENT_NUMERIC_CANDIDATE' or ss['status']!='PRESENT_NUMERIC_CANDIDATE':
                traces.append(dict(vintage=v,observation_date=str(d),bulk=bs,solo=ss,raw_status_equal=bs==ss))
        if bulk_dates!=solo_dates:
            raise ParityStop('finite date set mismatch',dict(stage='FINITE_DATE_SET',vintage=v,
                finite_missing_from_bulk=[str(d) for d in sorted(solo_dates-bulk_dates)],
                finite_extra_in_bulk=[str(d) for d in sorted(bulk_dates-solo_dates)],raw_missing_trace=traces))
        projected[v]=(bulk,solo,sorted(bulk_dates))
    def numeric(text):
        try:x=number(text)
        except (InvalidOperation,ValueError) as e:raise ParityStop('invalid decimal candidate') from e
        need(x.is_finite(),'non-finite candidate');return x
    summaries=[]
    for b in bindings:
        v=b['vintage'];bulk,solo,dates=projected[v]
        for d in dates:need(numeric(bulk[d])==numeric(solo[d]),'exact finite Decimal mismatch')
        bulk_state=selected_state(bulk,v,True,number=number)
        solo_state=selected_state(solo,v,True,number=number)
        need(bulk_state==solo_state,'LAST_FINITE21 projection mismatch')
        latest=dates[-1] if dates else None
        summaries.append(dict(vintage=v,full_window=[b['observation_start'],b['observation_end']],
            finite_dates=len(dates),bulk_raw_rows=len(bulk),solo_raw_rows=len(solo),
            projection_status='KNOWN_FINITE' if dates else 'NO_FINITE_IN_WINDOW',
            observation_date=str(latest) if latest else None,
            age_at_vintage_days=(date.fromisoformat(v)-latest).days if latest else None))
    return dict(passed=True,certificate=POLICY,strict_grid_parity=False,raw_statuses_equated=False,
        exact_finite_date_sets=True,exact_decimal_values=True,full_reference_windows=True,
        future_cells_missing_tokens=True,selected_state_api_equal=True,reference_windows=summaries,raw_missing_trace=traces,
        outside_reference_numeric_cells_parsed=False,fill_performed=False,source_model_admission=False,predictor_admission=False)
