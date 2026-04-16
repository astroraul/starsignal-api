## Makefile for toi4470_paper.tex
## Requires: pdflatex (TeX Live or MacTeX)
## Run: make

PAPER = toi4470_paper

.PHONY: all clean

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex
	pdflatex $(PAPER).tex
	pdflatex $(PAPER).tex   # second pass resolves cross-references

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.synctex.gz
