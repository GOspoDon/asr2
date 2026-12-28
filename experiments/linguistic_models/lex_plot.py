"""Plot measured micro-averages with no acoustic or language model dependencies."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('docs/results/linguistic_models/05_lexicon_constraints')
LABELS = ['Phone Loop','Context Loop','Словарь без G','Нульграмма','Биграмма','Триграмма']
TAGS = ['phone','context','lex','g0','g2','g3']


def plot():
    with (ROOT/'summary.csv').open(encoding='utf8') as f:
        data = {r['tag']:r for r in csv.DictReader(f)}
    y = np.arange(len(TAGS))
    for metric,title,file in [('proxy_PER_pct','G2P proxy PER, %','per'),
                              ('RTF','RTF декодера','rtf'),
                              ('errors','Ошибки фонем, шт.','errors')]:
        fig,ax = plt.subplots(figsize=(10,5.1),layout='constrained')
        ax.set_yticks(y,LABELS)
        ax.invert_yaxis()
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',alpha=.18)
        ax.set_axisbelow(True)
        ax.set_title(title+'  ·  150 записей',loc='left',pad=18,weight='bold')
        if metric=='errors':
            left = np.zeros(len(TAGS))
            for k,name,color in [('S','Замены','#28537b'),('D','Удаления','#e29a37'),('I','Вставки','#118374')]:
                values = np.array([int(data[t][k]) for t in TAGS])
                ax.barh(y,values,left=left,height=.6,color=color,label=name)
                left += values
            ax.legend(loc='lower right',frameon=False)
            ax.set_xlabel('Без штрафов, вес G = 1 при наличии G')
        else:
            for j,(suffix,label,color) in enumerate([('','Без штрафов','#28537b'),
                                                     ('_p','+1 за фонему','#118374'),
                                                     ('_w','+1 за слово','#c47a21')]):
                ids = [i for i,t in enumerate(TAGS) if t+suffix in data]
                values = [float(data[TAGS[i]+suffix][metric]) for i in ids]
                bars = ax.barh(y[ids]+(j-1)*.25,values,height=.22,color=color,label=label)
                ax.bar_label(bars,fmt='%.2f' if file=='per' else '%.3f',padding=4,fontsize=8)
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.07),frameon=False,ncol=3)
            ax.margins(x=.13)
        fig.savefig(ROOT/(file+'.png'),dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    plot()
