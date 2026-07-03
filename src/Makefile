# ============================================================================
#  Makefile -- Markowitz portfolio solver
#
#  Builds every .cpp in this directory into the `portfolioSolver` executable.
#  Mirrors the style of the Makefile supplied with the coursework.
# ============================================================================

CC        = g++
# Our own code is held to -Werror; the provided csv parser gets a relaxed rule
# below because it does not compile warning-clean on modern g++.
CFLAGS    = -Wall -Werror -std=c++11 -O2
CSVFLAGS  = -Wall -std=c++11 -O2
COMPILE   = $(CC) $(CFLAGS) -c
OBJFILES := $(patsubst %.cpp,%.o,$(wildcard *.cpp))
PROG_NAME = portfolioSolver

all: $(PROG_NAME)

$(PROG_NAME): $(OBJFILES)
	$(CC) -o $(PROG_NAME) $(OBJFILES)

# Provided third-party CSV parser: relaxed flags (no -Werror).
csv.o: csv.cpp csv.h
	$(CC) $(CSVFLAGS) -c -o $@ csv.cpp

%.o: %.cpp
	$(COMPILE) -o $@ $<

# Convenience: build then run from this directory (writes to ../results).
run: $(PROG_NAME)
	./$(PROG_NAME) ../data/asset_returns.csv ../results

clean:
	rm -f *.o $(PROG_NAME)
