# Licensed under the MIT License.

# Andrew Herbert's command line EDSAC emulator, built from a fixed commit.
EMULATOR_REPO = https://github.com/andrewjherbert/EDSAC-Emulator.git
EMULATOR_COMMIT = f7fb725b035a370ccd0ea830a62df736eba38d3c

BUILD_DIR = ./build
EMULATOR = $(BUILD_DIR)/emulator
TAPES = neural.e print.e main.e

.PHONY : all
all : $(BUILD_DIR)/tape

# The emulator repository includes binaries; build them from source.
$(EMULATOR)/edsac :
	rm -rf $(EMULATOR)
	git clone --quiet $(EMULATOR_REPO) $(EMULATOR)
	git -C $(EMULATOR) checkout --quiet $(EMULATOR_COMMIT)
	rm -f $(EMULATOR)/*.o $(EMULATOR)/*.exe $(EMULATOR)/edsac $(EMULATOR)/punch $(EMULATOR)/tprint
	$(MAKE) -C $(EMULATOR) --no-print-directory

# The notes in [ ] are for people: remove them, then punch one tape.
$(BUILD_DIR)/tape : $(TAPES) $(EMULATOR)/edsac
	sed -e 's/\[[^]]*\]//g' $(TAPES) | $(EMULATOR)/punch > $@

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
