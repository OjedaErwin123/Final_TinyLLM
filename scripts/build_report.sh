#!/usr/bin/env bash
# Compila el informe: figuras desde los CSV, Markdown completo y PDF con pandoc + xelatex (#39).
#
#   ./scripts/build_report.sh [salida.pdf]      (por defecto docs/report/report.pdf)
#
# Necesita python3 con matplotlib, pandoc y xelatex (texlive-xetex) con las fuentes DejaVu.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-docs/report/report.pdf}"
work=build/report
mkdir -p "$work"

python3 python/figures.py
python3 python/build_report.py --out "$work/informe.md"

cat > "$work/header.tex" <<'TEX'
\usepackage{float}
\floatplacement{figure}{H}
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\}}
\fvset{breaklines=true}
\usepackage[font=small,labelfont=bf]{caption}
\renewcommand{\appendixname}{Anexo}
\setlength{\emergencystretch}{3em}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\small}
% Portada: el logo de la UCB centrado encima del título, y la portada sola en su página.
\usepackage{titling}
\pretitle{\begin{center}\vspace*{1.5cm}\includegraphics[width=4cm]{fig/logo_ucb.png}\par\vspace{1.5cm}\LARGE\bfseries}
\posttitle{\par\end{center}\vspace{0.5cm}}
\postdate{\par\end{center}\thispagestyle{empty}\clearpage}
% Cada sección principal (y cada anexo) empieza en una página nueva; el índice queda solo.
\let\oldsection\section
\renewcommand{\section}{\clearpage\oldsection}
TEX
# Las imágenes de los \includegraphics escritos a mano se buscan desde docs/report.
echo "\\graphicspath{{$PWD/docs/report/}}" >> "$work/header.tex"

pandoc "$work/informe.md" -o "$out" \
  --from markdown+pipe_tables+implicit_figures \
  --pdf-engine=xelatex --toc --toc-depth=2 --number-sections \
  --resource-path=docs/report \
  -H "$work/header.tex" \
  -V documentclass=article -V papersize=a4 -V fontsize=11pt -V geometry:margin=2.5cm \
  -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" \
  -V monofontoptions="Scale=0.8" -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  -V toccolor=black
echo "$out"
