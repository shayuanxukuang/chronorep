"""Rebuild Figures 1–7 and S1 only, from existing predictions and tables."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PLOTS = ("overview.py", "history.py", "biology/plot.py", "upstream/plot.py",
         "theory/figure.py", "precapture/figure.py", "invivo/plot.py")
SOURCES = ("paper/opening", "paper/paired", "biology/results", "upstream/results",
           "theory/results", "precapture/results", "invivo/results", "paper/supplement", "biology/supplement", "transfer/results")

def draw(script):
    subprocess.run([sys.executable, "-B", script], check=True, cwd=ROOT,
                   env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1"})
    print("Rendered", script, flush=True)

def plates():
    lines = [r"% Generated from the manuscript by render_figures.py",
             r"\input{paper/style}", r"\hypersetup{pdftitle={ChronoRep figures}}",
             r"\begin{document}", r"\pagestyle{empty}\captionsetup{hypcap=false}"]
    for source in SOURCES:
        doc=(ROOT/(source+".tex")).read_text(encoding="utf8")
        blocks=re.findall(r"\\begin\{figure\}(?:\[[^]]+\])?(.*?)\\end\{figure\}",doc,re.S)
        if len(blocks)!=1:
            raise ValueError("Expected one figure in "+source)
        if source=="paper/supplement":
            lines += [r"\renewcommand{\thefigure}{S\arabic{figure}}",r"\setcounter{figure}{0}\renewcommand{\theHfigure}{S\arabic{figure}}"]
        lines += [r"\vspace*{\fill}",r"\noindent\begin{minipage}{\linewidth}",
                  blocks[0].strip().replace(r"\caption{",r"\captionof{figure}{"),
                  r"\end{minipage}\par\vfill\clearpage"]
    (ROOT/"Figures.tex").write_text("\n".join(lines+[r"\end{document}",""]), encoding="utf8", newline="\n")

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(draw,PLOTS))
    if all((ROOT/(s+".tex")).is_file() for s in SOURCES):
        plates()
        print("Run pdflatex Figures.tex twice for the captioned plates.")
    else:
        print("Rendered all seven main and three supplementary figures from the analysis archive.")