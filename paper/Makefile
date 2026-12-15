CC = latexmk
CFLAGS = -pdf -pdflatex="pdflatex -interaction=nonstopmode" -use-make

.PHONY: all clean deep_clean

all: main.pdf

main.pdf: $(wildcard *.tex *.bib figures/*.pdf tables/*.tex numbers/*.tex)

%.pdf: %.tex
	$(CC) $(CFLAGS) $<

clean:
	$(CC) -c

deep_clean: clean
	rm -f main.pdf
