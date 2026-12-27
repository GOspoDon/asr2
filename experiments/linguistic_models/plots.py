"""Графики по summary.csv. Требуется Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('docs/results/linguistic_models/01_ngram_order')
data = list(csv.DictReader((out/'summary.csv').open(encoding='utf8')))[2:]
assert [r['model'] for r in data]==list('0123')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True})
x = range(4)
for key,title,unit,factor in [
    ('WER','Ошибки распознавания слов','WER, %',100),
    ('CER','Ошибки распознавания символов','CER, %',100),
    ('PPL','Перплексия на фразах без OOV','Перплексия, логарифмическая шкала',1),
    ('RTF','Время декодирования на секунду речи','RTF',1),
    ('errors','Состав ошибок распознавания','Число ошибок',1),
    ('lm_bytes','Размер таблиц языковой модели','МиБ',1/2**20)]:
    fig,ax = plt.subplots(figsize=(8,4.6),layout='constrained')
    ax.set_title(title,loc='left',pad=15,weight='bold')
    ax.grid(axis='y',color='#dfe6ef')
    if key=='errors':
        for j,(k,label,color) in enumerate(zip('SDI',['Замены','Пропуски','Вставки'],
                                                ['#19647e','#dd7745','#6652a3'])):
            bars = ax.bar([i+(j-1)*.26 for i in x],[int(r[k]) for r in data],.24,
                          label=label,color=color)
            ax.bar_label(bars,fontsize=9,padding=2)
        ax.legend(ncols=3,loc='upper right',frameon=False)
        ax.set_ylim(0,ax.get_ylim()[1]*1.23)
    else:
        y = [float(r[key])*factor for r in data]
        ax.plot(x,y,'o-',color='#12687d',lw=2.5,ms=8)
        if key=='PPL':
            ax.set_yscale('log')
        ax.margins(x=.14,y=.24)
        if key!='PPL':
            ax.set_ylim(bottom=0)
        for i,v in enumerate(y):
            ax.annotate(f'{v:.4f}' if key=='RTF' else f'{v:.2f}',(i,v),
                        xytext=(0,10),textcoords='offset points',ha='center')
    ax.set_xticks(list(x))
    ax.set_xlabel('Порядок языковой модели')
    ax.set_ylabel(unit)
    fig.savefig(out/(key+'.png'),dpi=160)
    plt.close(fig)
