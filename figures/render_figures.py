"""Render the manuscript figures from the frozen checkpoint and saved decisions."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiment as base
import transformer_experiment as experiment

FIG = ROOT / "figures"
RESULTS = ROOT / "results"
INK, MUTED, GRID = "#142E42", "#415B68", "#D2DEE1"
BLUE, TEAL, RUST = "#215894", "#08756F", "#A85128"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "svg.fonttype": "path"})
def ru(x, n=2, signed=False):
    return format(x, ("+" if signed else "") + "." + str(n) + "f").replace(".", ",").replace("-", "−")

def export(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)

def txt(fig, x, y, s, size=12, bold=False, col=INK, **kw):
    return fig.text(x, y, s, fontsize=size, va="top", color=col,
                    weight="bold" if bold else "normal", linespacing=1.35, **kw)

def box(fig, x, y, w, h, heading, body, bg, col):
    fig.add_artist(FancyBboxPatch((x,y-h),w,h,transform=fig.transFigure,
                   boxstyle="round,pad=0.004,rounding_size=0.008",facecolor=bg,edgecolor="none",zorder=0))
    txt(fig,x+.012,y-.014,heading,12.5,True,col)
    txt(fig,x+.012,y-.061,body,11.5)

def arrow(fig,x,y,x2,y2):
    from matplotlib.patches import FancyArrowPatch
    fig.add_artist(FancyArrowPatch((x,y),(x2,y2),transform=fig.transFigure,
                   arrowstyle="-|>",mutation_scale=12,lw=1.25,color=MUTED))

def architecture():
    torch.set_num_threads(2)
    model, analogs, strength = experiment.load_model(base.MODELS / "gb_transformer.pt")
    block=base.period(experiment.windows(base.read_hourly("fr")),base.TEST,base.END,True)
    sample=tuple(x[:1] for x in block)
    parts=experiment.forecast(model,analogs,sample)
    point,draw=experiment.distribution(parts,strength)
    pred=point[0]; actual=base.saving(base.costs(sample[2]))[0]
    lo,hi=np.quantile(draw[0],[.05,.95],axis=0)
    rows=pd.read_csv(RESULTS/"transformer"/"transfer.csv")
    cutoff=rows.query("period=='test_2020' and training_region=='gb' and calibration_region=='fr'").threshold_g.item()
    d=int(pred.argmax())
    assert sample[0][0]==pd.Timestamp("2020-09-15") and d==1 and pred[d]<cutoff and strength==.5
    f=plt.figure(figsize=(12,6.4))
    txt(f,.035,.963,"Как из истории углеродоёмкости получается рекомендация",20,True)
    txt(f,.035,.887,"А   Расчёт для каждой задержки 1–6 ч",14,True)
    txt(f,.505,.887,"Б   Франция, 15 сентября 2020 г., 00:00",14,True)
    box(f,.036,.808,.202,.191,"Семь прошлых дней","Веса аналогов для\nкаждого сдвига →\nбазовый прогноз B.","#E5F2EF",TEAL)
    box(f,.255,.808,.210,.191,"Transformer","15 токенов за 4 недели.\nДва слоя, 4 головы.\nВыходы: поправка Δ и σ.","#E9F0F8",BLUE)
    arrow(f,.134,.611,.134,.555); arrow(f,.359,.611,.359,.555)
    box(f,.036,.547,.429,.147,"Прогноз экономии   S = B + 0,5 × Δ","S и масштаб ошибки σ выражены в граммах.\nПри запуске сразу экономия равна нулю.","#EFF3F4",INK)
    arrow(f,.134,.394,.134,.334);arrow(f,.359,.394,.359,.334)
    box(f,.036,.327,.202,.201,"Порог в граммах","Переносим, если\nлучший прогноз S\nстрого выше порога.","#E5F2EF",TEAL)
    box(f,.255,.327,.210,.201,"Правило 70%","Допускаем задержку,\nесли ≥70% сценариев\nдают экономию¹.","#E9F0F8",BLUE)
    txt(f,.037,.078,"¹ Среди допущенных стартов и запуска сразу сравниваются точечные прогнозы.",9.5,col=MUTED)
    ax=f.add_axes([.565,.314,.394,.388])
    x=np.arange(7)
    ax.fill_between(x,np.r_[0,lo],np.r_[0,hi],color="#D9E6F4")
    ax.plot(x,pred,color=BLUE,marker="o",lw=2.0,ms=5)
    ax.plot(x,actual,color=INK,marker="s",mfc="white",lw=1.5,ms=4.5)
    ax.axhline(0,color=MUTED,lw=.8)
    ax.axhline(cutoff,color=RUST,ls=(0,(5,3)),lw=1.5)
    ax.text(5.94,cutoff+.35,"Порог  "+ru(cutoff)+" г",ha="right",color=RUST,fontsize=10)
    ax.set(xlim=(-.12,6.12),ylim=(-13.5,9),xticks=x,yticks=[-10,-5,0,5],xlabel="Задержка запуска, ч",ylabel="Экономия, г CO₂-экв.")
    ax.grid(axis="y",lw=.55,color=GRID);ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([],[],color=BLUE,marker="o",label="Прогноз"),Line2D([],[],color=INK,marker="s",mfc="white",label="По архиву"),Patch(fc="#D9E6F4",label="90%-й интервал")],
              frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(-.09,1.04),fontsize=9.5,handlelength=1.4,columnspacing=1.2)
    txt(f,.539,.175,"Лучший прогноз — через 1 ч: "+ru(pred[d])+" г.",12.5,True)
    txt(f,.539,.130,"С французским порогом решение — старт сразу.\nПо архиву час ожидания сэкономил бы "+ru(actual[d])+" г.",11.4)
    export(f,"transformer-architecture")

def protocol():
    transfer=pd.read_csv(RESULTS/"transformer"/"transfer.csv").query("period=='test_2020'")
    lock=json.loads((RESULTS/"holdout_fr_2022"/"thresholds.json").read_text())["thresholds"]
    outcome=pd.read_csv(RESULTS/"holdout_fr_2022"/"test.csv").set_index("model")
    f=plt.figure(figsize=(11.6,6.3))
    txt(f,.035,.953,"Две проверки переноса прогноза во Францию",20,True)
    txt(f,.035,.857,"2020   Перенос порога между странами",15,True,BLUE)
    txt(f,.035,.791,"Обучение до сентября",12.5,True)
    txt(f,.035,.736,"Британский Transformer\nи французская модель\nтой же архитектуры.",11.7)
    txt(f,.350,.791,"1–14 сентября · 55 задач¹",12.5,True)
    txt(f,.350,.736,"Порог — 90-й процентиль\nзавышения прогноза среди\nпредложенных переносов².",11.7)
    txt(f,.679,.791,"Тест 15.09–31.12 · 431 задача",12,True)
    txt(f,.679,.736,"Модель / страна порога → экономия",10.8,col=MUTED)
    labels=["Британия / Британия","Британия / Франция","Франция / Франция"]
    for j,((_,r),label) in enumerate(zip(transfer.iterrows(),labels)):
        txt(f,.679,.692-.042*j,label,11)
        txt(f,.963,.692-.042*j,ru(r.saved_pct)+"%",11,True,BLUE,ha="right")
    for x in (.295,.627):arrow(f,x,.695,x+.037,.695)
    f.add_artist(Line2D([.035,.965],[.533,.533],transform=f.transFigure,color=GRID,lw=1.25))
    txt(f,.035,.493,"2022   Внешняя проверка при общем лимите риска 5%",15,True,TEAL)
    txt(f,.035,.422,"Фиксация моделей",12.5,True)
    txt(f,.035,.364,"Британские веса сохранены.\nСравниваются аналоги\nи аналоги с Transformer.",11.7)
    txt(f,.350,.422,"1–14 января · 55 задач",12.5,True)
    txt(f,.350,.364,"Максимум экономии при ≤2 вредных\nпереносах. Пороги: аналоги "+ru(lock["analogs"]["threshold_g"])+" г,\nTransformer "+ru(lock["transformer"]["threshold_g"])+" г.",11.3)
    txt(f,.679,.422,"Тест 15.01–31.12 · 1285 задач",12,True)
    txt(f,.679,.364,"Вредных переносов / все задачи",10.8,col=MUTED)
    for j,(key,label) in enumerate([("analogs","Аналоги"),("transformer","Transformer")]):
        r=outcome.loc[key]
        txt(f,.679,.309-.048*j,label,11)
        txt(f,.963,.309-.048*j,f"{int(r.harmful)} / {int(r.n)}  ·  "+ru(r.harmful_pct)+"%",11,True,TEAL,ha="right")
    for x in (.295,.627):arrow(f,x,.305,x+.037,.305)
    txt(f,.035,.164,"¹ По 55 задач в каждой стране.   ² Нижняя граница порога — 0 г.",10.5,col=MUTED)
    txt(f,.035,.105,"2020: реконструкция с учётом жизненного цикла и перетоков.   2022: прямые выбросы внутренней генерации RTE.",10.5,col=MUTED)
    export(f,"transfer-pipeline")

def differences():
    folder=RESULTS/"holdout_fr_2022"
    cmp=json.loads((folder/"comparison.json").read_text())
    d=pd.read_csv(folder/"decisions.csv")
    a=d.query("model=='analogs'").set_index("time")
    t=d.query("model=='transformer'").set_index("time")
    assert a.index.equals(t.index) and a.index.is_unique
    delta=t.saved_g-a.saved_g
    groups=[(t.delay>0)&(a.delay==0),(a.delay>0)&(t.delay==0),(a.delay>0)&(t.delay>0)&(a.delay!=t.delay)]
    counts=[int(g.sum()) for g in groups]; gains=[delta[g].sum() for g in groups]
    same=int((a.delay==t.delay).sum())
    assert sum(counts)+same==cmp["n"] and np.isclose(sum(gains),delta.sum())
    assert np.isclose(100*delta.sum()/a.now_g.sum(),cmp["diff_pp"])
    f=plt.figure(figsize=(11.6,5.7))
    txt(f,.035,.946,"Когда модели выбрали разное время запуска",20,True)
    txt(f,.035,.858,f"Франция, 2022 г.   Из {len(a)} задач одинаковое время выбрано для {same}, разное — для {sum(counts)}.",12.5,col=MUTED)
    txt(f,.035,.740,"А   Вклад в разность экономии, г CO₂-экв.",13.5,True)
    txt(f,.666,.740,"Б   Разность на всём тесте",13.5,True)
    ax=f.add_axes([.274,.300,.322,.323])
    ax.axvline(0,color=INK,lw=.95)
    for i,v in enumerate(gains):
        ax.barh(i,v,color=TEAL if v>0 else RUST,height=.46)
        ax.plot(v,i,marker="|",color=INK,ms=9)
        if v < -50:
            ax.text(v/2,i,ru(v,2,True),ha="center",va="center",fontsize=10.5,color="white",weight="bold")
        else:
            ax.text(v+(6 if v>=0 else -6),i,ru(v,2,True),ha="left" if v>=0 else "right",va="center",fontsize=10.5)
    ax.set(yticks=[],ylim=(2.55,-.55),xlim=(-195,260),xticks=[-150,-75,0,75,150,225])
    for i,(label,n) in enumerate(zip(["Перенос только у Transformer","Перенос только у аналогов","Обе выбрали разные задержки"],counts)):
        ax.text(-.025,i,label+f"\nn = {n}",va="center",ha="right",transform=ax.get_yaxis_transform(),fontsize=10.8,linespacing=1.32)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="x",labelsize=9)
    ax.set_xlabel("Экономия Transformer минус аналоги, г",fontsize=10)
    txt(f,.667,.623,ru(cmp["diff_pp"],2,True)+" п. п.",23,True,BLUE)
    txt(f,.667,.527,"95%-й парный интервал",11.5)
    ci=f.add_axes([.678,.367,.26,.117])
    lo,hi=cmp["lower95_pp"],cmp["upper95_pp"]
    ci.axvline(0,color=MUTED,lw=1,ls="--")
    ci.hlines(.5,lo,hi,color=BLUE,lw=2)
    ci.plot([lo,hi],[.5,.5],"|",color=BLUE,ms=10)
    ci.plot(cmp["diff_pp"],.5,"o",color=BLUE,ms=7)
    ci.set(ylim=(0,1),xlim=(-.19,.38),yticks=[],xticks=[lo,0,hi])
    ci.set_xticklabels([ru(lo),"0",ru(hi,2,True)]);ci.tick_params(axis="x",labelsize=10)
    ci.spines["left"].set_visible(False);ci.set_xlabel("Процентные пункты",fontsize=10)
    txt(f,.035,.158,"Итого "+ru(delta.sum(),2,True)+" г. Почти вся суммарная разность связана с решением, переносить ли задачу.",13,True)
    txt(f,.035,.087,"Положительное значение означает большую экономию у Transformer. Сравниваются системы с их собственными порогами.",10.3,col=MUTED)
    export(f,"holdout-decisions")

if __name__=="__main__":
    architecture()
    protocol()
    differences()
