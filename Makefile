CC ?= cc
CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O2 -Iinclude
LDFLAGS ?= -lm
SRCS := src/tensor.c src/ops.c

.PHONY: all test examples clean

all: test examples

test: tests/smoke.c $(SRCS)
	mkdir -p build
	$(CC) $(CFLAGS) $(SRCS) tests/smoke.c -o build/smoke $(LDFLAGS) && ./build/smoke

examples: examples/linear_step.c examples/mse_step.c examples/axpy_step.c examples/mlp_step.c $(SRCS)
	mkdir -p build
	$(CC) $(CFLAGS) $(SRCS) examples/linear_step.c -o build/linear_step $(LDFLAGS) && ./build/linear_step
	$(CC) $(CFLAGS) $(SRCS) examples/mse_step.c -o build/mse_step $(LDFLAGS) && ./build/mse_step
	$(CC) $(CFLAGS) $(SRCS) examples/axpy_step.c -o build/axpy_step $(LDFLAGS) && ./build/axpy_step
	$(CC) $(CFLAGS) $(SRCS) examples/mlp_step.c -o build/mlp_step $(LDFLAGS) && ./build/mlp_step

clean:
	rm -rf build

.PHONY: test-all
test-all: test
	@if [ -f "Cargo.toml" ] && command -v cargo >/dev/null 2>&1; then \
		cargo test; \
	fi
