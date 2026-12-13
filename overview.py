"""Figure 1. Illustrative counts and design, drawn as vector primitives."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon, FancyArrowPatch
import journal_style as js

def main():
    js.setup()
    # Coordinates are in typographic points at single-page text width.
    W,H=508,288
    fig=plt.figure(figsize=(W/72,H/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    def label(x,y,s,size=8,ha='center',bold=False):
        ax.text(x,y,s,color='black',fontsize=size,weight='bold' if bold else 'normal',
                va='center',ha=ha)
    def line(x1,y1,x2,y2,width=.65):
        ax.plot([x1,x2],[y1,y2],lw=width,color='black',solid_capstyle='butt')
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',
                     mutation_scale=7,color="black",lw=.7,shrinkA=0,shrinkB=0))
    def box(x,y,w,h):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='none',edgecolor='black',lw=.65))
    def mark(x,y,k):
        if k==0:
            ax.add_patch(Circle((x,y),3.5,facecolor=js.BLUE,edgecolor='black',lw=.4))
        else:
            ax.add_patch(Polygon([(x,y-4),(x-4,y+3.15),(x+4,y+3.15)],
                         facecolor=js.RED,edgecolor='black',lw=.4))
    def comp(x,y,v,w=57):
        for left,width,color in [(x,w*v,js.BLUE),(x+w*v,w*(1-v),js.RED)]:
            ax.add_patch(Rectangle((left,y-4.5),width,9,facecolor=color,edgecolor='none'))
        box(x,y-4.5,w,9)
        line(x+w*v,y-4.5,x+w*v,y+4.5)
    for y,s in [(7,'a'),(103,'b'),(214,'c')]:label(1,y,s,10,'left',True)
    label(57,9,'Early family')
    for x,y in [(42,44),(54,35),(57,51),(69,42)]:
        ax.add_patch(Circle((x,y),6,facecolor='white',edgecolor='black',lw=.65))
        for j,t in enumerate([.4,1.2,.6]):line(x+j*2-2,y-2.7,x+j*2-2,y+2.7,t)
    label(57,76,'RNA → mean '+r'$p_i$')
    line(82,43,104,43)
    line(104,28,104,58)
    for row,y in enumerate([28,58]):
        a,b=(3,2) if row==0 else (2,3)
        arrow(104,y,123,y)
        label(142,y,'Well '+str(row+1))
        box(165,y-9,76,18)
        for j in range(5):mark(176.5+13.2*j,y,int(j>=a))
        arrow(247,y,267,y)
        label(297,y,(r'$a$' if row==0 else r'$b$')+f' = ({a}, {b})')
        mark(359,y,row)
    label(203,9,'Captured cells')
    label(297,9,'Counts')
    label(359,9,'Leader')
    mark(161,77,0)
    label(170,77,'Class 1',7.5,'left')
    mark(213,77,1)
    label(222,77,'Class 2',7.5,'left')
    line(388,18,388,67)
    label(399,24,'Mean = (0.5, 0.5)',8,'left')
    label(399,43,r'Unique leaders  $U = 1$',8,'left')
    label(399,62,r'Same leader  $J = 0$',8,'left')
    # Separate draws have the same marginal law as the shared draw.
    for base,shared in [(20,False),(273,True)]:
        label(base+113,103,('Shared composition  '+r'$(w)$') if shared else
              ('Independent compositions  '+r'$(1-w)$'),8.4)
        label(base+30,144,r'Dirichlet$(\alpha\,p_i)$',8)
        if shared:
            arrow(base+63,144,base+88,144)
            comp(base+94,144,.64)
        for j,y in enumerate([129,159]):
            if not shared:
                arrow(base+63,144,base+88,y)
                comp(base+94,y,[.64,.37][j])
            arrow(base+156,144 if shared else y,base+183,y)
            label(base+206,y,r'$a,\ n_1$' if not j else r'$b,\ n_2$',8.4)
    label(254,186,r'$P(a,b\mid p_i,n_1,n_2)=(1-w)\,P_I+w\,P_S$',9)
    # A common target bracket makes the calibration/test distinction explicit.
    for x0,x1,s in [(21,151,'Source'),(194,502,'Held-out target')]:
        line(x0,226,x1,226)
        for z in [x0,x1]:line(z,226,z,231)
        label((x0+x1)/2,215,s,8.4)
    for x,w,s,t in [(21,130,'Training families','Fit the RNA predictor'),
                    (194,139,'16 calibration families',r'Adjust $p_i$ and fit $\alpha$'),
                    (373,129,'Test families','Score counts and agreement')]:
        box(x,237,w,38)
        label(x+w/2,248,s,8.2)
        label(x+w/2,264,t,7.5)
    arrow(154,256,190,256)
    arrow(336,256,369,256)
    js.save(fig,Path(__file__).resolve().parent/'figures'/'design')
    plt.close(fig)
if __name__=='__main__':main()