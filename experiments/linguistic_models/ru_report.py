"""06: pool edit counts and durations, verify 04 fingerprints and 05 references."""
from .ru_run import signature, GRID, CFG, compare
from .ru_tree import ROOT, LOCAL, OUT, table, read, dump, csvout


def pool(rows, corpus):
    first = rows[0]
    def total(k):
        return sum(x[k] for x in rows)
    out = {k:first[k] for k in ('tag','mode','lm_scale','phone_cost','word_cost')}
    for k in ('phones','words','S','D','I','errors','seconds','decode_s','unfinished'):
        out[k] = total(k)
    we = total('word_errors') if first['word_errors']!='' else ''
    return dict(**out, corpus=corpus,processed=len(rows),coverage_pct=100,
                proxy_PER_pct=100*total('errors')/total('phones'),word_errors=we,
                WER_pct=100*we/total('words') if we!='' else '',RTF=total('decode_s')/total('seconds'))


def report():
    sig = signature()
    data = table(ROOT/'manifest.csv')
    old = OUT.parent/'05_lexicon_constraints'
    assert len(set(m['audio_sha256'] for m in data))==len(data)==150
    for m,n in zip(data,table(old/'manifest.csv'),strict=True):
        assert all(m[k]==n[k] for k in ('uid','audio_sha256','phones','words','corpus','seconds'))
    tags,summary,by,all_rows,pairs = {},[],[],[],[]
    verified = 0
    for tag,(name,scale,pp,wp) in GRID.items():
        doc = read(LOCAL/(tag+'.json'))
        assert doc['signature']==sig
        rows = doc['rows']
        verified += compare(tag,rows)
        for r,m in zip(rows,data,strict=True):
            assert r['uid']==m['uid'] and r['tag']==tag
            n,seconds,words = int(m['phones']),float(m['seconds']),int(m['words'])
            e = r['S']+r['D']+r['I']
            assert n+r['I']-r['D']==r['hyp_phones'] and r['decode_s']>0
            we = r['word_errors']
            r.update(corpus=m['corpus'],mode=name,lm_scale=scale if name.startswith('g') else '',
                     phone_cost=pp,word_cost=wp,phones=n,seconds=seconds,words=words,errors=e,
                     proxy_PER_pct=100*e/n,WER_pct='' if we=='' else 100*we/words,RTF=r['decode_s']/seconds)
        tags[tag] = rows
        all_rows.extend(rows)
        summary.append(pool(rows,'all'))
        for corpus in sorted(set(r['corpus'] for r in rows)):
            by.append(pool([r for r in rows if r['corpus']==corpus],corpus))
    assert verified==600 and len(all_rows)==2700
    for pair in table(old/'paired.csv'):
        a,b = pair['before'],pair['after']
        delta = [y['errors']-x['errors'] for x,y in zip(tags[a],tags[b],strict=True)]
        pairs.append(dict(before=a,after=b,improved=sum(x<0 for x in delta),same=delta.count(0),
                          worse=sum(x>0 for x in delta),delta_errors=sum(delta),
                          delta_pp=100*sum(delta)/summary[0]['phones']))
    for name,records in [('summary',summary),('by_corpus',by),('utterance_metrics',all_rows),
                         ('paired',pairs)]:
        csvout(ROOT/(name+'.csv'),records)
    dump(ROOT/'validation.json',dict(signature=sig,decoder=CFG,configurations=len(tags),
         recordings=len(data),decodes=len(all_rows),corpus_rows=len(by),matched_04=verified,
         unfinished=sum(r['unfinished'] for r in all_rows),proxy_phones=summary[0]['phones']))


if __name__=='__main__':
    report()
