# Licensed under the MIT License.

COBC = cobc
COBC_FLAGS = -x -O2 -Wall
BUILD_DIR = ./build
MODULES = neural.cob rand.cob
COPYBOOKS = network.cpy logic.cpy

.PHONY : all
all : $(BUILD_DIR)/cobolmain $(BUILD_DIR)/digits

$(BUILD_DIR)/cobolmain : main.cob $(MODULES) $(COPYBOOKS)
	mkdir -p $(@D)
	$(COBC) $(COBC_FLAGS) -o $@ main.cob $(MODULES)

$(BUILD_DIR)/digits : digits.cob $(MODULES) $(COPYBOOKS)
	mkdir -p $(@D)
	$(COBC) $(COBC_FLAGS) -o $@ digits.cob $(MODULES)

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
