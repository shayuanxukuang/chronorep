"""Shared print defaults for ChronoRep. Use setup() before creating any axes."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.font_manager as fm

BLUE = "#0072B2"
RED = "#D55E00"
GREEN = "#009E73"
GRAY = "#555555"
BLACK = "#111111"
GOLD = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
def setup():
    available = {entry.name for entry in fm.fontManager.ttflist}
    choices = [name for name in ("Arial", "Helvetica", "Liberation Sans") if name in available]
    if not choices:
        raise RuntimeError("Install Arial, Helvetica or Liberation Sans before rendering.")
    font=choices[0]
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif':choices, 'font.size':7.8,
        'text.color':BLACK, 'axes.labelcolor':BLACK, 'axes.edgecolor':BLACK,
        'axes.titlecolor':BLACK, 'axes.labelsize':8.0, 'axes.titlesize':8.3,
        'axes.titleweight':'normal', 'axes.linewidth':.65, 'axes.grid':False,
        'axes.spines.left':True, 'axes.spines.bottom':True, 'axes.spines.right':False,
        'axes.spines.top':False,'axes.axisbelow':True, 'axes.facecolor':'white',
        'axes.prop_cycle':mpl.cycler(color=[BLUE,RED,GREEN,GRAY,GOLD,PURPLE,SKY]),
        'xtick.color':BLACK,'ytick.color':BLACK,
        'xtick.major.size':3.0,'ytick.major.size':3.0,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.direction':'out','ytick.direction':'out','xtick.labelsize':7.3,'ytick.labelsize':7.3,
        'xtick.major.pad':2.4, 'ytick.major.pad':2.4,'axes.labelpad':3.0,
        'figure.facecolor':'white','savefig.facecolor':'white', 'savefig.transparent':False,
        'font.weight':'normal', 'lines.linewidth':1.0,'lines.markersize':3.7,
        'legend.frameon':False, 'legend.fontsize':7.1,'legend.title_fontsize':7.3,
        'legend.labelcolor':BLACK, 'legend.handlelength':1.6,'legend.handletextpad':.45,
        'legend.columnspacing':1.1,'mathtext.fontset':'custom','mathtext.rm':font,
        'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.sf':font,
        'mathtext.cal':font, 'mathtext.tt':font, 'mathtext.default':'regular',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none', 'hatch.linewidth':.5
    })
    return font

def panel(ax,label,x=-.16,y=1.06,**kwargs):
    kw=dict(transform=ax.transAxes, ha='left', va='bottom', fontsize=10,
            fontweight='bold', color='black',clip_on=False)
    kw.update(kwargs)
    return ax.text(x,y,label.lower(),**kw)

def save(fig,stem):
    stem=Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    common=dict(bbox_inches='tight',pad_inches=.045,dpi=400,facecolor='white')
    fig.savefig(stem.with_suffix('.pdf'),metadata={'Creator':'ChronoRep','CreationDate':None,'ModDate':None},**common)
    fig.savefig(stem.with_suffix('.png'),**common)