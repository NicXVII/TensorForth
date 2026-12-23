CC       = gcc
SRCDIR   = src
INCDIR   = include
BUILDDIR = build
TARGET   = tensorforth

SRCS     = $(wildcard $(SRCDIR)/*.c)
OBJS     = $(SRCS:$(SRCDIR)/%.c=$(BUILDDIR)/%.o)
LIB_OBJS = $(filter-out $(BUILDDIR)/main.o,$(OBJS))
TESTS    = $(BUILDDIR)/test_stack $(BUILDDIR)/test_lexer

CFLAGS   = -O3 -Wall -Wextra -I$(INCDIR) -D_GNU_SOURCE
LDFLAGS  = -lm

# OpenMP: on macOS it comes from Homebrew's libomp
ifeq ($(shell uname), Darwin)
    BREW_PREFIX := $(shell brew --prefix libomp)
    CFLAGS  += -Xpreprocessor -fopenmp -I$(BREW_PREFIX)/include
    LDFLAGS += -L$(BREW_PREFIX)/lib -lomp
else
    CFLAGS  += -fopenmp
endif

.PHONY: all test examples clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(BUILDDIR)/%.o: $(SRCDIR)/%.c $(wildcard $(INCDIR)/*.h) | $(BUILDDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILDDIR)/test_%: tests/test_%.c $(LIB_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(BUILDDIR):
	mkdir -p $@

# Smoke tests for the stack and the lexer (run inside build/)
test: $(TESTS)
	cd $(BUILDDIR) && ./test_stack && ./test_lexer

# Run every program in examples/
examples: $(TARGET)
	@for f in examples/*.tensorforth; do echo "== $$f"; ./$(TARGET) $$f || exit 1; done

clean:
	rm -rf $(BUILDDIR) $(TARGET)
