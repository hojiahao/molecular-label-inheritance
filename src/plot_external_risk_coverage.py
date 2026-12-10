"""Render the archived risk curves to a vector PDF using PGFPlots and pdfLaTeX."""
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "outputs" / "external_risk_coverage"
TEMPLATE = r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\definecolor{sim}{HTML}{222222}
\definecolor{hist}{HTML}{0072B2}
\definecolor{pair}{HTML}{CC5500}
\begin{document}
\begin{tikzpicture}[font=\sffamily\small]
\begin{groupplot}[group style={group size=3 by 1,horizontal sep=0.8cm},
width=5.4cm,height=4.5cm,scale only axis,axis lines=left,
xmin=7,xmax=103,ymin=-1,ymax=32,
xtick={10,25,50,75,100},ytick={0,10,20,30},tick align=outside,
ylabel style={font=\sffamily\small},grid=major,
grid style={black!11},title style={font=\sffamily\bfseries},
xlabel={Pairs retained (\%)},legend style={font=\sffamily\small,draw=none},
legend columns=3,legend cell align=left]
BODY
\end{groupplot}
\node[anchor=north] at ([yshift=-1.15cm]group c2r1.south) {\pgfplotslegendfromname{risklegend}};
\end{tikzpicture}
\end{document}
"""
STYLES = {"similarity": ("sim,solid,mark=*", "Similarity"),
          "transform_history": ("hist,dashed,mark=square*", "Historical substitution"),
          "direct_pair": ("pair,dashdotted,mark=triangle*", "Direct pair regression")}


def main():
    with (DEST / "risk.csv").open() as stream:
        values = list(csv.DictReader(stream))
    parts = []
    for index,panel in enumerate(("Sanford-Burnham","AstraZeneca","Biogen")):
        n = next(r["screened"] for r in values if r["panel"] == panel)
        display = panel.replace("-", "--")
        opts = [f"title={{{display} ($n={int(n):,}$)}}"]
        if index == 0:
            opts += [r"ylabel={Erroneous copies (\%)}","legend to name=risklegend"]
        parts.append(r"\nextgroupplot["+",".join(opts)+"]")
        for method,(style,label) in STYLES.items():
            points = [r for r in values if r["panel"]==panel and r["method"]==method]
            coords = " ".join(f"({r['target_percent']},{100*float(r['risk']):.5f})" for r in points)
            parts.append(r"\addplot+[" + style + ",line width=1.05pt,mark size=2pt] coordinates {" + coords + "};")
            if index == 0:
                parts.append(r"\addlegendentry{"+label+"}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"curve.tex").write_text(TEMPLATE.replace("BODY","\n".join(parts)))
        for _ in range(2):
            subprocess.run(["pdflatex","-halt-on-error","-interaction=batchmode","curve.tex"],cwd=work,check=True)
        shutil.copyfile(work/"curve.pdf",DEST/"risk_coverage.pdf")


if __name__ == "__main__":
    main()
