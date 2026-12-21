# Licensed under the MIT License.

FC = gfortran
FFLAGS = -std=legacy -O2 -Wall -Wno-conversion -Wno-unused-dummy-argument
BUILD_DIR = ./build

.PHONY : all
all : $(BUILD_DIR)/main $(BUILD_DIR)/digits

$(BUILD_DIR)/main : main.f neural.f rand.f
	mkdir -p $(@D)
	$(FC) $(FFLAGS) -o $@ $^

$(BUILD_DIR)/digits : digits.f neural.f rand.f lineio.f
	mkdir -p $(@D)
	$(FC) $(FFLAGS) -o $@ $^

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
