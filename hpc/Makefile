MPICXX ?= mpicxx
CXXFLAGS = -O3 -fopenmp -std=c++17

all: similarity_search

similarity_search: similarity_search.cpp
	$(MPICXX) $(CXXFLAGS) similarity_search.cpp -o similarity_search

clean:
	rm -f similarity_search