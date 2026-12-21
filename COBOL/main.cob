      * Licensed under the MIT License.
      *
      * Teaches a network XOR, XNOR, OR, AND, NOR and NAND.
       IDENTIFICATION DIVISION.
       PROGRAM-ID. MAIN.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       78  ITERS                   VALUE 4000.
       COPY "logic.cpy".
       01  NETWORK.
           COPY "network.cpy".
       01  RAND-NAME               PIC X(30) VALUE "SIMPLE-RAND".
       01  LEARNING-RATE           PIC S99V9(16) COMP-5 VALUE 1.
       01  INPUTS.
           05  INPUT-VAL           PIC S99V9(16) COMP-5
                                   OCCURS 256 TIMES.
       01  TARGETS.
           05  TARGET-VAL          PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
       01  I                       BINARY-LONG UNSIGNED.
       01  K                       BINARY-LONG UNSIGNED.
       01  R                       BINARY-LONG UNSIGNED.
       01  C                       BINARY-LONG UNSIGNED.
       01  SHOW-PREDICTION         PIC 9.999.
       01  SHOW-WEIGHT             PIC --9.999999.

       PROCEDURE DIVISION.
       MAIN-PARAGRAPH.
           MOVE 2 TO N-INPUTS
           MOVE 2 TO N-HIDDEN
           MOVE 6 TO N-OUTPUTS
           CALL "NETWORK-INIT" USING NETWORK RAND-NAME

           PERFORM VARYING I FROM 0 BY 1 UNTIL I = ITERS
               COMPUTE K = FUNCTION MOD(I, 4) + 1
               PERFORM LOAD-CASE
               CALL "NETWORK-TRAIN" USING NETWORK INPUTS TARGETS
                   LEARNING-RATE
           END-PERFORM

           DISPLAY "Result after " ITERS " iterations"
           DISPLAY "        XOR  XNOR    OR   AND   NOR  NAND"
           PERFORM VARYING K FROM 1 BY 1 UNTIL K > 4
               PERFORM LOAD-CASE
               CALL "NETWORK-PREDICT" USING NETWORK INPUTS
               DISPLAY CASE-IN(K, 1) "," CASE-IN(K, 2) " ="
                   NO ADVANCING
               PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-OUTPUTS
                   COMPUTE SHOW-PREDICTION ROUNDED = OUTPUT-VAL(C)
                   DISPLAY " " SHOW-PREDICTION NO ADVANCING
               END-PERFORM
               DISPLAY X"0A" NO ADVANCING
           END-PERFORM
           PERFORM PRINT-NETWORK
           STOP RUN.

       LOAD-CASE.
           PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-INPUTS
               MOVE CASE-IN(K, C) TO INPUT-VAL(C)
           END-PERFORM
           PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-OUTPUTS
               MOVE CASE-OUT(K, C) TO TARGET-VAL(C)
           END-PERFORM.

       PRINT-NETWORK.
           DISPLAY "weights hidden:"
           PERFORM VARYING R FROM 1 BY 1 UNTIL R > N-INPUTS
               PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-HIDDEN
                   COMPUTE SHOW-WEIGHT ROUNDED = WEIGHT-HIDDEN(R, C)
                   DISPLAY SHOW-WEIGHT NO ADVANCING
               END-PERFORM
               DISPLAY X"0A" NO ADVANCING
           END-PERFORM
           DISPLAY "biases hidden:"
           PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-HIDDEN
               COMPUTE SHOW-WEIGHT ROUNDED = BIAS-HIDDEN(C)
               DISPLAY SHOW-WEIGHT NO ADVANCING
           END-PERFORM
           DISPLAY X"0A" NO ADVANCING
           DISPLAY "weights output:"
           PERFORM VARYING R FROM 1 BY 1 UNTIL R > N-HIDDEN
               PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-OUTPUTS
                   COMPUTE SHOW-WEIGHT ROUNDED = WEIGHT-OUTPUT(R, C)
                   DISPLAY SHOW-WEIGHT NO ADVANCING
               END-PERFORM
               DISPLAY X"0A" NO ADVANCING
           END-PERFORM
           DISPLAY "biases output:"
           PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-OUTPUTS
               COMPUTE SHOW-WEIGHT ROUNDED = BIAS-OUTPUT(C)
               DISPLAY SHOW-WEIGHT NO ADVANCING
           END-PERFORM
           DISPLAY X"0A" NO ADVANCING.
       END PROGRAM MAIN.
