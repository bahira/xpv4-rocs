CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_rocs: xp_rocs.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: run clean

run: xp_rocs
	./xp_rocs

clean:
	rm -f xp_rocs xp_rocs.exe
