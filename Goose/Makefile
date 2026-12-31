# Licensed under the MIT License.

# Goose (https://github.com/aardappel/goose) compiles to C. This builds with
# a pinned Goose release, checked against the SHA-256 GitHub publishes for
# it, and the C compiler on PATH (clang or gcc). The release is for Linux
# on x86-64.
GOOSE_VERSION = v2026.8
GOOSE_SHA256 = 6c80b17f02a2c9ce77cd67b611f5c4963c56cd6a2cf59100b3b21342faf299a2
GOOSE_NAME = goose-$(GOOSE_VERSION)-linux-x64
GOOSE_URL = https://github.com/aardappel/goose/releases/download/$(GOOSE_VERSION)/$(GOOSE_NAME).tar.gz

BUILD_DIR = ./build
GOOSE = $(BUILD_DIR)/$(GOOSE_NAME)/goose

.PHONY : all
all : $(BUILD_DIR)/main

$(GOOSE) :
	@test "$$(uname -sm)" = "Linux x86_64" || { echo "The Goose release here is for Linux on x86-64"; exit 1; }
	mkdir -p $(BUILD_DIR)
	curl -fsSL --retry 3 -o $(BUILD_DIR)/goose.tar.gz $(GOOSE_URL)
	echo "$(GOOSE_SHA256)  $(BUILD_DIR)/goose.tar.gz" | sha256sum -c --quiet
	tar -xzf $(BUILD_DIR)/goose.tar.gz -C $(BUILD_DIR)
	rm $(BUILD_DIR)/goose.tar.gz
	touch $@

# goose check also reports warnings, such as redundant casts.
$(BUILD_DIR)/main : main.goose neural.goose semeion.goose $(GOOSE)
	$(GOOSE) check main.goose
	$(GOOSE) build -o $@ main.goose

.PHONY : clean
clean :
	-rm -r $(BUILD_DIR)
