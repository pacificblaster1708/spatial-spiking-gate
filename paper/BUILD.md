# Compile the article and all seven figures

Use main.tex as the root file. The complete submission source is written in LaTeX. All diagrams, data plots, sample points, bars, arrows, labels, legends, equations and tables are typeset in the same TeX run. All numeric inputs are provided. A Python environment, external image assets, shell escape and dataset downloads are unnecessary for compilation.

- On Overleaf, upload the source ZIP as a new project, select main.tex and use XeLaTeX with BibTeX.
- With Tectonic, run `tectonic main.tex` inside this folder.
- With TeX Live, run `latexmk -xelatex main.tex`. Use a distribution with PGF/TikZ, the standard LaTeX packages and BibTeX installed.

## Editing the illustrations

| File inside figures/ | Contents |
| --- | --- |
| style.tex | Shared colors, fonts, arrows and PGF circle primitives |
| architecture.tex | Dynamic graph network and its two readouts |
| association.tex | Swapped spike fields and count matrices |
| routing.tex | Threshold and backward routing choices |
| probes.tex | Measured permutation changes and neighbor reads |
| case_maps.tex | Two corrections and one regression |
| distribution.tex | First-layer current and voltage histograms |
| repairs.tex | Per-class repairs and regressions |

The files in figures/data/ contain the projected point coordinates, color indices, histogram heights, paired counts and score labels. Edit the layout and labels in the corresponding top-level figure source. The color scale is formed inside TeX. The optional export_tex_data.py utility in the research repository regenerates the numeric inputs from the pilot measurements. It is independent of the TeX build.

