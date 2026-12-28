"""Verify complete runs, aggregate micro-averages and paired differences."""
from .lex_run import GRID, CFG, signature
from .lex_prepare import LOCAL, DEST, rows, read, sha, csvout, dump, CUSTOM


def summary(data, corpus):
    first = data[0]
    def total(k):
        return sum(r[k] for r in data)
    n = len(data)
    expected = sum(corpus=='all' or x['corpus']==corpus for x in rows(DEST/'manifest.csv'))
    assert n == expected
    wer = '' if first['word_errors']=='' else 100*total('word_errors')/total('words')
    return dict(tag=first['tag'],corpus=corpus,mode=first['mode'],lm_scale=first['lm_scale'],
                phone_cost=first['phone_cost'],word_cost=first['word_cost'],
                processed=n,coverage_pct=100*n/expected,unfinished=total('unfinished'),
                phones=total('phones'),S=total('S'),D=total('D'),I=total('I'),
                proxy_PER_pct=100*total('errors')/total('phones'),words=total('words'),
                word_errors='' if wer=='' else total('word_errors'),WER_pct=wer,
                audio_s=total('seconds'),decode_s=total('decode_s'),RTF=total('decode_s')/total('seconds'))


def report():
    sig = signature()
    data = rows(DEST/'manifest.csv')
    all_rows, by, summary_rows, pairs = [], [], [], []
    tags = {}
    for tag,(mode,scale,pp,wp) in GRID.items():
        subset = []
        for m in data:
            doc = read(LOCAL/(tag+'-'+m['uid']+'.json'))
            r = doc['row']
            assert doc['signature']==sig and r['uid']==m['uid'] and r['tag']==tag
            n,seconds,words = int(m['phones']),float(m['seconds']),int(m['words'])
            e = r['S']+r['D']+r['I']
            assert n+r['I']-r['D']==r['hyp_phones'] and r['decode_s']>0
            we = r['word_errors']
            r.update(corpus=m['corpus'],mode=mode,lm_scale=scale if mode.startswith('g') else '',
                     phone_cost=pp,word_cost=wp,phones=n,seconds=seconds,words=words,errors=e,
                     proxy_PER_pct=100*e/n,WER_pct='' if we=='' else 100*we/words,RTF=r['decode_s']/seconds)
            subset.append(r)
        assert len(set(r['uid'] for r in subset))==150
        all_rows.extend(subset)
        summary_rows.append(summary(subset,'all'))
        for corpus in sorted(set(r['corpus'] for r in subset)):
            by.append(summary([r for r in subset if r['corpus']==corpus],corpus))
        tags[tag] = subset
    for a,b in [('phone','context'),('context','lex'),('context','g0'),('lex','g0'),
                ('g0','g2'),('g2','g3'),('g0','g3'),('g2','g2s'),('g3','g3s'),
                ('phone_p','context_p'),('context_p','lex_p'),('lex_p','g0_p'),
                ('g0_p','g2_p'),('g2_p','g3_p')]+[(k[:-2],k) for k in GRID if '_' in k]:
        delta = [y['errors']-x['errors'] for x,y in zip(tags[a],tags[b])]
        pairs.append(dict(before=a,after=b,improved=sum(x<0 for x in delta),same=delta.count(0),
                          worse=sum(x>0 for x in delta),delta_errors=sum(delta),
                          delta_pp=100*sum(delta)/sum(int(m['phones']) for m in data)))
    for name,records in [('summary',summary_rows),('by_corpus',by),('utterance_metrics',all_rows),
                         ('paired',pairs)]:
        csvout(DEST/(name+'.csv'),records)
    dump(DEST/'validation.json',dict(signature=sig,decoder=CFG,configurations=len(tags),
         recordings=len(data),decodes=len(all_rows),unique_audio=len(set(m['audio_sha256'] for m in data)),
         corpus_rows=len(by),phones_used=len(set(sum(read(LOCAL/'proxy.json').values(),[]))),
         model={f:sha(CUSTOM/f) for f in ('model.json','weights.npz','transition.npz')}))


if __name__ == '__main__':
    report()
