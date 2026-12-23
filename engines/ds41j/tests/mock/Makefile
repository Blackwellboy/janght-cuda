# Builds the CPU-only mock engine dlopened by janght-serve's unit & integration tests.
#   make -C engines/ds41j/tests/mock          -> engines/ds41j/build/libjanght_mock.{so,dylib}
#   cd engines/ds41j/serve && cargo test
CC     ?= cc
BUILD  ?= ../../build
CFLAGS ?= -O2 -std=c11 -Wall -Wextra
UNAME  := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  LIB := $(BUILD)/libjanght_mock.dylib
  LDSHARED := -dynamiclib
else
  LIB := $(BUILD)/libjanght_mock.so
  LDSHARED := -shared
endif

$(LIB): janght_mock.c ../../include/janght_capi.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -fPIC $(LDSHARED) -I../../include janght_mock.c -o $@ -lpthread -lm

.PHONY: clean
clean:
	rm -f $(LIB)
