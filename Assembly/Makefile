# Licensed under the MIT License.

AS = nasm
ASFLAGS = -f elf64 -w+all -w-reloc-abs-qword -w-reloc-rel-dword
LD = ld
BUILD_DIR = ./build
MODULES = $(BUILD_DIR)/neural.o $(BUILD_DIR)/rand.o $(BUILD_DIR)/io.o

.PHONY : all
all : $(BUILD_DIR)/main $(BUILD_DIR)/digits

$(BUILD_DIR)/%.o : %.asm neural.inc io.inc
	mkdir -p $(@D)
	$(AS) $(ASFLAGS) -o $@ $<

$(BUILD_DIR)/main : $(BUILD_DIR)/main.o $(MODULES)
	$(LD) -o $@ $^

$(BUILD_DIR)/digits : $(BUILD_DIR)/digits.o $(MODULES)
	$(LD) -o $@ $^

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
