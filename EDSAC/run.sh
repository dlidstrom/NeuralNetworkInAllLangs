#!/bin/sh
# Licensed under the MIT License.
#
# Put the tape in the reader, press Clear and Start, and print what the
# teleprinter types. The emulator reports the stop order on stderr.
cd "$(dirname "$0")" || exit 1
./build/emulator/edsac < build/tape 2> build/stop.txt | ./build/emulator/tprint
grep -q "Execution Halted" build/stop.txt || { cat build/stop.txt >&2; exit 1; }
