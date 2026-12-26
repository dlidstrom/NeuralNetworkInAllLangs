# Licensed under the MIT License.

# HolyC is the language Terry A. Davis wrote for TempleOS. This builds with
# hcc (https://github.com/Jamesbarford/holyc-lang), a HolyC compiler for
# Linux, from a pinned release checked against its published SHA-256.
HCC_VERSION = v0.0.17-beta-release
HCC_SHA256_x86_64 = a222f3629fcbb5c079684618c1b136429056492ce3779df6dd6109fb26ff31f8
HCC_SHA256_aarch64 = fa331621e476807da6f503414ba84bb500fec7353dd8a980e9b9b5f9dd82438b
ARCH := $(shell uname -m)
HCC_NAME = hcc-$(HCC_VERSION)-linux-$(ARCH)
HCC_URL = https://github.com/Jamesbarford/holyc-lang/releases/download/$(HCC_VERSION)/$(HCC_NAME).zip

BUILD_DIR = ./build
HCC_DIR = $(abspath $(BUILD_DIR)/$(HCC_NAME))
HCC = $(HCC_DIR)/hcc --install-dir $(HCC_DIR)

.PHONY : all
all : $(BUILD_DIR)/main $(BUILD_DIR)/digits

$(HCC_DIR)/hcc :
	@test -n "$(HCC_SHA256_$(ARCH))" || { echo "No hcc release for $(ARCH)"; exit 1; }
	mkdir -p $(BUILD_DIR)
	curl -fsSL -o $(BUILD_DIR)/hcc.zip $(HCC_URL)
	echo "$(HCC_SHA256_$(ARCH))  $(BUILD_DIR)/hcc.zip" | sha256sum -c --quiet
	unzip -q -o $(BUILD_DIR)/hcc.zip -d $(BUILD_DIR)
	touch $@

$(BUILD_DIR)/main : Main.HC Neural.HC Rand.HC $(HCC_DIR)/hcc
	$(HCC) -o $@ Main.HC

$(BUILD_DIR)/digits : Digits.HC Neural.HC Rand.HC $(HCC_DIR)/hcc
	$(HCC) -o $@ Digits.HC

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
