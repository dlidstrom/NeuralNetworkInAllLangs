# Licensed under the MIT License.

# On an ARM64 machine this uses the native assembler and linker. Elsewhere
# it uses the cross tools (binutils-aarch64-linux-gnu on Debian and Ubuntu),
# and the programs need qemu-user to run.
ifeq ($(shell uname -m),aarch64)
CROSS ?=
else
CROSS ?= aarch64-linux-gnu-
endif
AS = $(CROSS)as
LD = $(CROSS)ld
BUILD_DIR = ./build
MODULES = $(BUILD_DIR)/neural.o $(BUILD_DIR)/rand.o $(BUILD_DIR)/io.o

.PHONY : all
all : $(BUILD_DIR)/main $(BUILD_DIR)/digits

$(BUILD_DIR)/%.o : %.s common.inc neural.inc io.inc
	mkdir -p $(@D)
	$(AS) --fatal-warnings -o $@ $<

$(BUILD_DIR)/main : $(BUILD_DIR)/main.o $(MODULES)
	$(LD) -o $@ $^

$(BUILD_DIR)/digits : $(BUILD_DIR)/digits.o $(MODULES)
	$(LD) -o $@ $^

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
