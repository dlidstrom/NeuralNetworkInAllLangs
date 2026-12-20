      * Licensed under the MIT License.
      * Truth table: two inputs, then XOR XNOR OR AND NOR NAND.
       01  TRUTH-TABLE-DATA.
           05  PIC X(8) VALUE "00010011".
           05  PIC X(8) VALUE "01101001".
           05  PIC X(8) VALUE "10101001".
           05  PIC X(8) VALUE "11011100".
       01  TRUTH-TABLE REDEFINES TRUTH-TABLE-DATA.
           05  CASE-ROW            OCCURS 4 TIMES.
               10  CASE-IN         PIC 9 OCCURS 2 TIMES.
               10  CASE-OUT        PIC 9 OCCURS 6 TIMES.
