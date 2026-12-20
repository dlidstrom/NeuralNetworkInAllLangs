      * Licensed under the MIT License.
      * The network and its trainer. COPY this below an 01 level.
      * Numbers are fixed-point decimals, which GnuCOBOL adds far
      * faster than COMP-2. They hold about as many digits as a double.
      * Raise the OCCURS limits here if you need a larger network.
           05  N-INPUTS            BINARY-LONG UNSIGNED.
           05  N-HIDDEN            BINARY-LONG UNSIGNED.
           05  N-OUTPUTS           BINARY-LONG UNSIGNED.
           05  WH-ROW              OCCURS 256 TIMES.
               10  WEIGHT-HIDDEN   PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  BIAS-HIDDEN         PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  WO-ROW              OCCURS 32 TIMES.
               10  WEIGHT-OUTPUT   PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  BIAS-OUTPUT         PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  HIDDEN-VAL          PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  OUTPUT-VAL          PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  GRAD-HIDDEN         PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
           05  GRAD-OUTPUT         PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
