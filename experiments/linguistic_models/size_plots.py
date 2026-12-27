"""Шесть графиков для трёх порядков. Используется только итоговая таблица."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path("docs/results/linguistic_models/02_corpus_size")
COLORS = ("#006E7E","#C34E11","#6947AD")
NAMES = ("Униграмма","Биграмма","Триграмма")
FIGURES = [
    ("WER","Ошибки распознавания слов","WER, %",100),
    ("CER","Ошибки распознавания символов","CER, %",100),
    ("PPL","Перплексия на 101 фразе без OOV","Перплексия · логарифмическая шкала",1),
    ("coverage","Покрытие наблюдавшимися n-граммами","Покрытие, %",100),
    ("RTF","Время поиска на секунду речи","RTF",1),
    ("lm_bytes","Размер массивов языковой модели","МиБ",1/2**20),
]


def main():
    with (ROOT/"summary.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==19
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.axisbelow":True})
    for key,title,unit,factor in FIGURES:
        fig,ax = plt.subplots(figsize=(8.6,5.1))
        fig.subplots_adjust(left=.14,bottom=.18,top=.76,right=.955)
        fig.text(.07,.91,title,fontsize=15,weight="bold",color="#152B42")
        ax.set_xscale("log")
        if key=="PPL":
            ax.set_yscale("log")
        for i in range(3):
            values = [r for r in rows if r["model"]==str(i+1)]
            x = [int(r["tokens"])/1e6 for r in values]
            assert x==[.1,.5,1,3,5,10]
            y = [float(r[key])*factor for r in values]
            ax.plot(x,y,marker=("o","s","^")[i],color=COLORS[i],lw=2.2,ms=7,
                    label=NAMES[i],linestyle=("-","--","-.")[i])
        ax.set_xticks(x,["0,1","0,5","1","3","5","10"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Объём обучения, млн слов · логарифмическая шкала",labelpad=9)
        ax.set_ylabel(unit,labelpad=9)
        if key=="PPL":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:,.0f}".replace(","," ")))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}".replace(".",",")))
        ax.grid(axis="both",color="#dce5eb")
        ax.margins(x=.04,y=.12)
        fig.legend(loc="upper left",bbox_to_anchor=(.055,.895),ncols=3,frameon=False)
        fig.savefig(ROOT/(key+".png"),dpi=165)
        plt.close(fig)


if __name__=="__main__":
    main()
