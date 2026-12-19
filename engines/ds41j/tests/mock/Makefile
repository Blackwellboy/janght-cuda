# Builds the CPU-only mock engine that ds41-serve's unit tests dlopen.
#   make -C engines/ds41j/tests/mock          -> engines/ds41j/build/libds41_mock.{so,dylib}
#   cd engines/ds41j/front && cargo test
CC     ?= cc
BUILD  ?= ../../build
CFLAGS ?= -O2 -std=c11 -Wall -Wextra
UNAME  := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  LIB := $(BUILD)/libds41_mock.dylib
  LDSHARED := -dynamiclib
else
  LIB := $(BUILD)/libds41_mock.so
  LDSHARED := -shared
endif

$(LIB): ds41_mock.c ../../include/ds41_fast.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -fPIC $(LDSHARED) -I../../include ds41_mock.c -o $@ -lpthread -lm

.PHONY: clean
clean:
	rm -f $(LIB)
