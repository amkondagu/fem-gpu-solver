CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -fopenmp
CPPFLAGS += -Iinclude
BUILD ?= build
COMMON = src/io/read_mtx.cpp src/cpu/spmv.cpp src/reordering/rcm.cpp
HEADERS = $(wildcard include/*.h) src/cpu/solver.cpp src/cpu/solver_openmp.cpp src/cpu/benchmark.cpp

.PHONY: all cpu gpu test tsan
all: cpu
cpu: $(BUILD)/run_cpu_benchmarks
$(BUILD):
	mkdir -p $@
$(BUILD)/run_cpu_benchmarks: src/cpu/run_cpu_benchmarks.cpp $(COMMON) $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(COMMON) -o $@
$(BUILD)/test_rcm: tests/correctness/test_rcm.cpp src/reordering/rcm.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< src/reordering/rcm.cpp -o $@
$(BUILD)/test_solver: tests/correctness/test_solver.cpp $(COMMON) $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(COMMON) -o $@
test: $(BUILD)/test_rcm $(BUILD)/test_solver
	$(BUILD)/test_rcm
	$(BUILD)/test_solver
gpu:
	$(MAKE) -f Makefile.gpu_cg
tsan:
	$(MAKE) -B BUILD=build/tsan CXXFLAGS='-O1 -g -std=c++20 -fopenmp -fsanitize=thread' build/tsan/test_solver build/tsan/test_rcm
	TSAN_OPTIONS=halt_on_error=1 build/tsan/test_rcm
	TSAN_OPTIONS=halt_on_error=1 build/tsan/test_solver
