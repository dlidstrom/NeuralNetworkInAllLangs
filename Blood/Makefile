# Licensed under the MIT License.

# Blood (https://blood-lang.org) is a new compiled language with typed
# effects. This builds with a pinned Blood release, checked against the
# SHA-256 in that release's SHA256SUMS.txt. Blood needs Clang 16 or later.
#
# Blood compiles every .blood file below its package.blood, and the
# toolchain has some of its own, so the sources live in src/ and the
# toolchain goes in build/.
BLOOD_VERSION = 0.0.26
BLOOD_SHA256_x86_64 = 48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6
BLOOD_SHA256_aarch64 = 5dfb7513c951b806aa32caf6c2bfedefd07e509571634624f5f27062ad219870
BLOOD_HOST_x86_64 = linux-x86_64
BLOOD_HOST_aarch64 = linux-arm64
ARCH := $(shell uname -m)
BLOOD_ARCHIVE = blood-$(BLOOD_VERSION)-$(BLOOD_HOST_$(ARCH)).tar.gz
BLOOD_URL = https://github.com/anomalyco/blood/releases/download/v$(BLOOD_VERSION)/$(BLOOD_ARCHIVE)

BUILD_DIR = ./build
BLOOD_DIR = $(abspath $(BUILD_DIR)/blood-$(BLOOD_VERSION))
BLOOD = $(BLOOD_DIR)/blood
SOURCES = $(wildcard src/*.blood) src/blood-lint.json

.PHONY : all
all : $(BUILD_DIR)/main $(BUILD_DIR)/digits

$(BLOOD) :
	@test -n "$(BLOOD_SHA256_$(ARCH))" || { echo "No Blood release for $(ARCH)"; exit 1; }
	mkdir -p $(BLOOD_DIR)
	curl -fsSL --retry 3 -o $(BUILD_DIR)/blood.tar.gz $(BLOOD_URL)
	echo "$(BLOOD_SHA256_$(ARCH))  $(BUILD_DIR)/blood.tar.gz" | sha256sum -c --quiet
	tar -xzf $(BUILD_DIR)/blood.tar.gz -C $(BLOOD_DIR)
	rm $(BUILD_DIR)/blood.tar.gz
	touch $@

$(BUILD_DIR)/main : $(SOURCES) $(BLOOD)
	cd src && $(BLOOD) build neural.xor.main -o $(abspath $@)

$(BUILD_DIR)/digits : $(SOURCES) $(BLOOD)
	cd src && $(BLOOD) build neural.digits.main -o $(abspath $@)

# Blood's own checks: types, effects and ownership, then its linter.
.PHONY : check
check : $(BLOOD)
	cd src && $(BLOOD) check && $(BLOOD) lint

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
