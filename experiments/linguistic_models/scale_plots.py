"""Графики по измерениям основного прохода."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

ROOT = Path("docs/results/linguistic_models/03_lm_scale")
COLORS = ("#006A80","#B74317")
NAMES = ("Биграмма","Триграмма")


def number(x, _):
    return f"{x:g}".replace(".",",")


def draw(rows,filename,title,panels):
    fig,axes = plt.subplots(len(panels),1,figsize=(9,2.1+3.1*len(panels)),squeeze=False)
    fig.subplots_adjust(left=.115,right=.965,top=1-.99/fig.get_figheight(),
                        bottom=.75/fig.get_figheight(),hspace=.45)
    fig.text(.055,1-.34/fig.get_figheight(),title,size=15,weight="bold",color="#142F40")
    handles = []
    for j,(key,label,zoom) in enumerate(panels):
        ax = axes[j,0]
        ax.axvline(1,color="#5A6471",lw=1.5,ls=":")
        if key=="length_ratio":
            ax.axhline(1,color="#8493A2",lw=1)
        for i,series in enumerate(rows):
            use = [r for r in series if not zoom or .3<=r["lm_scale"]<=1.4]
            x = [r["lm_scale"] for r in use]
            y = [r[key]*(100 if key in ("WER","CER") else 1) for r in use]
            line, = ax.plot(x,y,color=COLORS[i],marker=("o","s")[i],ms=5,
                          lw=2,ls=("-","--")[i],label=NAMES[i])
            if not j:
                handles.append(line)
            if key in ("WER","CER"):
                for r in use:
                    if r[key]==min(a[key] for a in series):
                        ax.scatter(r["lm_scale"],r[key]*100,s=185,marker="*",zorder=6+i,
                                   edgecolors="white",linewidth=.7,color=COLORS[i])
        if zoom:
            ax.set_xticks([i/10 for i in range(3,15)])
        else:
            ax.set_xticks([0,.2,.4,.6,.8,1,1.2,1.4,1.6,1.8,2,2.5,3])
        ax.set_ylabel(label)
        ax.xaxis.set_major_formatter(FuncFormatter(number))
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.grid(color="#DEE7EC",lw=.8)
        ax.margins(x=.025,y=.12)
    axes[-1,0].set_xlabel("Вес языковой модели (lm_scale)",labelpad=9)
    handles.append(Line2D([],[],color="#5A6471",ls=":",label="Штатный вес 1,0"))
    if filename in ("WER","CER"):
        handles.append(Line2D([],[],color="#344353",ls="",marker="*",ms=12,label="Минимум"))
    fig.legend(handles=handles,ncols=len(handles),loc="upper left",frameon=False,
               bbox_to_anchor=(.04,1-.42/fig.get_figheight()))
    fig.savefig(ROOT/(filename+".png"),dpi=155)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.axisbelow":True})
    with (ROOT/"summary.csv").open(encoding="utf8") as f:
        data = [{k:float(v) for k,v in r.items() if k!="corpus"} for r in csv.DictReader(f)]
    rows = [[r for r in data if r["order"]==k] for k in (2,3)]
    assert all(len(group)==19 for group in rows)
    for key,title in [("WER","Доля словесных ошибок"),("CER","Доля символьных ошибок")]:
        draw(rows,key,title,[(key,key+", %",False),(key,key+", % · фрагмент",True)])
    draw(rows,"errors","Состав словесных ошибок",[
        ("I","Вставки",False),("D","Пропуски",False),("S","Замены",False)])
    for key,title,label in [
        ("RTF","Время декодирования на секунду аудио","RTF"),
        ("active_mean","Среднее число активных токенов","Токенов на кадр"),
        ("length_ratio","Отношение длины гипотезы к длине эталона","Слов в гипотезе / в эталоне")]:
        draw(rows,key,title,[(key,label,False)])


if __name__=="__main__":
    main()
