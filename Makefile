CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -fopenmp
CPPFLAGS += -Iinclude
BUILD ?= build
COMMON = src/io/read_mtx.cpp src/cpu/spmv.cpp src/reordering/rcm_optimized.cpp
HEADERS = $(wildcard include/*.h) src/cpu/solver.cpp src/cpu/solver_openmp.cpp src/cpu/benchmark.cpp

.PHONY: all cpu gpu test test-runner tsan
all: cpu
cpu: $(BUILD)/run_cpu_benchmarks
$(BUILD):
	mkdir -p $@
$(BUILD)/run_cpu_benchmarks: src/cpu/run_cpu_benchmarks.cpp $(COMMON) $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(COMMON) -o $@
$(BUILD)/test_rcm: tests/correctness/test_rcm.cpp src/reordering/rcm_optimized.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< src/reordering/rcm_optimized.cpp -o $@
$(BUILD)/test_solver: tests/correctness/test_solver.cpp $(COMMON) $(HEADERS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(COMMON) -o $@
test: $(BUILD)/test_rcm $(BUILD)/test_solver
	$(BUILD)/test_rcm
	$(BUILD)/test_solver
test-runner:
	bash tests/runner/test_contracts.sh
gpu:
	$(MAKE) -f Makefile.gpu_cg
tsan:
	TSAN_CXX=$(CXX) bash scripts/validation/run_tsan.sh $(BUILD)/tsan
