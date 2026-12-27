"""Сравнение ширины луча и ограничения числа активных токенов."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path("docs/results/linguistic_models/04_beam_width")
PALETTE = ("#006977","#BA491C","#5948A6","#955284")


def number(x,_):
    return f"{x:g}".replace(".",",")


def read(path):
    with path.open(encoding="utf8") as f:
        return [{k:float(v) for k,v in row.items() if k!="corpus"} for row in csv.DictReader(f)]


def plot(groups,title,key,ylabel,filename,focus=False):
    fig,axes = plt.subplots(2 if focus else 1,1,squeeze=False,
                            figsize=(9.6,8.2 if focus else 5.3))
    h = fig.get_figheight()
    fig.subplots_adjust(left=.115,right=.955,top=1-1.08/h,bottom=.69/h,hspace=.38)
    fig.text(.055,1-.34/h,title,fontsize=15,weight="bold",color="#132E40")
    handles = []
    for j,ax in enumerate(axes[:,0]):
        for i,(name,series) in enumerate(groups):
            sub = [r for r in series if not j or r["beam"]>=10]
            x = [r["beam"] for r in sub]
            y = [r[key]*(100 if key in ("WER","cap_fraction") else 1) for r in sub]
            line, = ax.plot(x,y,marker=("o","s","^","D")[i],color=PALETTE[i],
                           lw=2,ls=("-","--","-.",":")[i],ms=5,label=name)
            if not j:
                handles.append(line)
            if key=="WER":
                for a,b in zip(x,y):
                    if b==min(r[key]*100 for r in series):
                        ax.scatter(a,b,s=180,marker="*",zorder=6+i,color=PALETTE[i],
                                   edgecolors="white",linewidth=.65)
        ax.set_xticks(x)
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.set_ylabel(ylabel+(" · фрагмент" if j else ""))
        ax.grid(color="#DDE5E9",lw=.8)
        ax.margins(x=.03,y=.12)
    if key=="WER":
        handles.append(Line2D([],[],color="#283D49",ls="",marker="*",ms=12,label="Минимум"))
    axes[-1,0].set_xlabel("Ширина луча (beam)",labelpad=9)
    fig.legend(handles=handles,ncols=len(handles),loc="upper left",frameon=False,
               columnspacing=1.35,bbox_to_anchor=(.04,1-.47/h))
    fig.savefig(filename,dpi=155)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.axisbelow":True})
    for extra in (False,True):
        folder = ROOT/"max_active" if extra else ROOT
        data = read(folder/"summary.csv")
        assert len(data)==(15 if extra else 48)
        if extra:
            groups = [(f"Лимит {n:,}".replace(","," "),[r for r in data if r["limit"]==n])
                      for n in (3000,6000,12000)]
        else:
            groups = [(("Биграмма" if k==2 else "Триграмма")+f" {s:.1f}".replace(".",","),
                       [r for r in data if (r["order"],r["lm_scale"])==(k,s)])
                      for k,s in [(2,.6),(2,1.),(3,.8),(3,1.)]]
        for key,title,label in [
            ("WER","Доля словесных ошибок","WER, %"),
            ("RTF","Время поиска на секунду аудио","RTF"),
            ("active_mean","Среднее число активных токенов","Токенов на кадр"),
            ("cap_fraction","Достижение лимита активных токенов","Доля кадров, %")]:
            plot(groups,title+(" · триграмма 0,8" if extra else ""),key,label,
                 folder/(key+".png"),key=="WER" and not extra)


if __name__=="__main__":
    main()
