# Makefile for the quail documentation

SPHINXOPTS    = -W --keep-going
SPHINXBUILD   = sphinx-build
BUILDDIR      = _build

.PHONY: help html notebooks clean

help:
	@echo "  html       build the HTML documentation in $(BUILDDIR)/html"
	@echo "  notebooks  execute the tutorial notebooks in place (outputs are committed)"
	@echo "  clean      remove $(BUILDDIR)"

html:
	$(SPHINXBUILD) $(SPHINXOPTS) -b html . $(BUILDDIR)/html

notebooks:
	python execute_notebooks.py

clean:
	rm -rf $(BUILDDIR)
