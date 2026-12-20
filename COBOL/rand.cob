      * Licensed under the MIT License.
      *
      * The simple random number generator shared by all languages.
      * The other implementations multiply in 32-bit unsigned integers,
      * so the product must wrap at 2 ** 32 to get the same numbers.
       IDENTIFICATION DIVISION.
       PROGRAM-ID. SIMPLE-RAND.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       78  P                       VALUE 2147483647.
       78  A                       VALUE 16807.
       78  TWO-TO-THE-32           VALUE 4294967296.
       01  CURRENT-VALUE           BINARY-DOUBLE UNSIGNED VALUE 1.
       LINKAGE SECTION.
       01  RANDOM-VALUE            PIC S99V9(16) COMP-5.
       PROCEDURE DIVISION USING RANDOM-VALUE.
           COMPUTE CURRENT-VALUE = FUNCTION MOD(
               FUNCTION MOD(CURRENT-VALUE * A, TWO-TO-THE-32), P)
           COMPUTE RANDOM-VALUE = CURRENT-VALUE / P
           GOBACK.
       END PROGRAM SIMPLE-RAND.
