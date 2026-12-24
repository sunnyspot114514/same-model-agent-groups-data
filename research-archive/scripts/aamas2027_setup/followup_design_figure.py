"""Vector workflow diagram for the shared-start benchmark adaptation."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[2]


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.1,3.3))
    ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
    def box(x,y,w,h,text,color='#f0f4f6'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.08',
                     facecolor=color,edgecolor='#66808f',linewidth=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    def arrow(a,b,color='#66808f',style='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=.9,color=color,linestyle=style))
    box(.1,2.0,1.65,.85,'One fixed question\nPermuted options')
    box(2.2,2.0,1.65,.85,'Three initial answers\nMeasured once'.replace('initial answers','initial\nanswers'))
    arrow((1.83,2.42),(2.15,2.42))
    centers=[4.1,2.7,1.3]
    for y,title,color in zip(centers,['I: own labels','L: own + live peers','R: own + donor peers'],['#e8f1f7','#fff0e5','#edf5e9']):
        box(5.0,y-.4,2.25,.8,title+'\nTwo updates × 3 agents',color)
        arrow((3.91,2.42),(4.93,y))
        box(8.0,y-.42,1.8,.84,'Final panel\nAgreement\nAccuracy',color)
        arrow((7.32,y),(7.94,y))
    ax.text(4.3,4.6,'Same initial triple copied into each branch',ha='center',fontsize=9,weight='bold')
    arrow((6.2,2.23),(6.2,1.78),color='#538754',style='--')
    ax.text(7.28,2.0,'Frozen peer\nlabels only',ha='center',va='center',fontsize=7.5,color='#3d6b3e')
    box(.1,.1,3.3,.8,'Initial 3 + 6 fresh\nindependent samples\n9-sample vote',color='#f4f1fa')
    arrow((.92,1.94),(.92,.91));arrow((3.02,1.94),(3.02,.91))
    ax.text(5.0,.15,'One live path: 3 initial + 6 updates = 9 calls\nAll three branches plus fresh vote calls: 27 unique calls',fontsize=8,va='bottom')
    fig.subplots_adjust(left=.01,right=.99,top=.96,bottom=.03)
    dest=ROOT/'paper/aamas2027_v2/figures';dest.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest/'benchmark_design.pdf');fig.savefig(dest/'benchmark_design.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
