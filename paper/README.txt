Beat the Moving Average First: Benchmarking Protein Distance and Contact Forecasts
Research article and Supporting Information | 22 December 2026

Keep the paper directory intact. Build the two PDFs separately from here:

for doc in main supporting; do
  for pass in 1 2 3; do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$doc.tex" || exit 1
  done
done

Three passes stabilize cross-references. The 9-page article (main.tex) and
7-page Supporting Information (supporting.tex; Sections S1-S5) share preamble.tex.
Each reads its own manually curated .bbl. No BibTeX, Python, GPU or data download
is needed. Use TeX Live with lmodern, psnfss (Times/Helvetica), hyperref, amsmath,
graphicx, booktabs, xcolor, geometry and glyphtounicode. Figures are vector PDFs.

The main text includes Data and Software Availability, a description of the
separate SI file, and declarations.tex. Methods and Acknowledgments describe
AI assistance. The model identifier in preamble.tex refers to the earlier
revision. The SI has its own numbering, figures, tables and bibliography.

The earlier scripts, protocol and verification code are at:
https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/b36a2b8de20c7142ed2e6f01ff8de48c35a93ea4/revision
Post hoc scripts, summary tables and receipts are at:
https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/9fa47031ac7436ab9e111b0975ca2611f3f015f3/revision/posthoc

Table 6 uses only the L4 comparisons in revision/posthoc/results/L4/ranges.csv.
The earlier deletion analysis is in SI Section S3. Tables S5 and S6 come from
the independent verification records. The private score, prediction, model and
audit archives are not part of the public source. In particular, a public
summary cannot reproduce the fixed-fit interval without the private scores.

Software license
The MIT License covers Aaron Wu's original software in the GitHub repository,
including the code at the snapshot above. It does not cover this manuscript,
the figures, data, scores, model weights or third-party material. The ATLAS
and mdCATH data terms are unchanged. See the license and scope statement:
https://github.com/jinsixiong9-coder/beat-the-moving-average-first/blob/4a892e74597914980af444e358df6805d1e08d87/LICENSE
https://github.com/jinsixiong9-coder/beat-the-moving-average-first/blob/4a892e74597914980af444e358df6805d1e08d87/README.md#license
