CC      ?= gcc
CFLAGS  ?= -O3 -march=native -shared -fPIC -Wall -Wextra
PYTHON  ?= python3

ASTAR_SRC := source/gridnav/astar_c.c
ASTAR_SO  := source/gridnav/libastar_c.so

.PHONY: all build clean check bench-approaches bench-crn bench-rgb help

all: build

build: $(ASTAR_SO)

$(ASTAR_SO): $(ASTAR_SRC)
	$(CC) $(CFLAGS) -o $@ $< -lm
	@echo "Built $@"

clean:
	rm -f $(ASTAR_SO)

check: build
	$(PYTHON) -c "import sys; sys.path.insert(0, 'source'); import gridnav.agent as A, gridnav.planner as P; print('Profiles:', list(A.PROFILES)); ok = P._ASTAR_LIB is not None; print('C99 library loaded:', ok, '| micro_dock_c:', ok and hasattr(P._ASTAR_LIB, 'micro_dock_c')); sys.exit(0 if ok and hasattr(P._ASTAR_LIB, 'micro_dock_c') else 1)"

bench-approaches: build
	$(PYTHON) source/gridnav/benchmark_approaches.py

bench-crn: build
	$(PYTHON) source/gridnav/benchmark_neon.py --profiles neon_v3,neon_v4,opus_v5 --seeds 4

bench-rgb: build
	$(PYTHON) source/gridnav/rgb_gauntlet.py --profiles neon_v3,neon_v4,opus_v5

help:
	@echo "Targets (activate rob-perc conda env or pass PYTHON=/path/to/python):"
	@echo "  make                 Compile source/gridnav/astar_c.c -> source/gridnav/libastar_c.so"
	@echo "  make check           Verify Python imports and C99 library (incl. micro_dock_c)"
	@echo "  make clean           Remove compiled shared library"
	@echo "  make bench-approaches Run 3-paradigm distinct-approach benchmark (VLAD vs VisualMap vs gridnav)"
	@echo "  make bench-crn       Run 48-episode/profile Paired CRN stress benchmark (neon_v3, neon_v4, opus_v5)"
	@echo "  make bench-rgb       Run 4-maze unseen RGB gauntlet benchmark (neon_v3, neon_v4, opus_v5)"
