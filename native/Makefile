CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra
LDLIBS ?= -lfplll -lmpfr -lgmp

reduce: reduce.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $< $(LDFLAGS) -o $@ $(LDLIBS)

.PHONY: clean
clean:
	$(RM) reduce
