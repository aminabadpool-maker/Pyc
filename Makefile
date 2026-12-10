CC ?= cc
CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O2 -Iinclude
SRCS := src/tensor.c src/ops.c

.PHONY: all test examples clean

all: test examples

test: tests/smoke.c $(SRCS)
	mkdir -p build
	$(CC) $(CFLAGS) $(SRCS) tests/smoke.c -o build/smoke && ./build/smoke

examples: examples/linear_step.c examples/mse_step.c examples/axpy_step.c $(SRCS)
	mkdir -p build
	$(CC) $(CFLAGS) $(SRCS) examples/linear_step.c -o build/linear_step && ./build/linear_step
	$(CC) $(CFLAGS) $(SRCS) examples/mse_step.c -o build/mse_step && ./build/mse_step
	$(CC) $(CFLAGS) $(SRCS) examples/axpy_step.c -o build/axpy_step && ./build/axpy_step

clean:
	rm -rf build
