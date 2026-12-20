      * Licensed under the MIT License.
      *
      * Fully connected network, one hidden layer, sigmoid activation.
      *
      *   CALL "NETWORK-INIT"    USING NETWORK RAND-NAME
      *   CALL "NETWORK-PREDICT" USING NETWORK INPUTS
      *   CALL "NETWORK-TRAIN"   USING NETWORK INPUTS TARGETS RATE
      *
      * INPUTS and TARGETS are tables of PIC S99V9(16) COMP-5.

      *----------------------------------------------------------------
      * Set N-INPUTS, N-HIDDEN and N-OUTPUTS before calling.
      * RAND-NAME names the program that supplies random numbers in
      * the range 0 to 1, so you can plug in your own.
      *----------------------------------------------------------------
       IDENTIFICATION DIVISION.
       PROGRAM-ID. NETWORK-INIT.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       01  I                       BINARY-LONG UNSIGNED.
       01  J                       BINARY-LONG UNSIGNED.
       01  RANDOM-VALUE            PIC S99V9(16) COMP-5.
       LINKAGE SECTION.
       01  NETWORK.
           COPY "network.cpy".
       01  RAND-NAME               PIC X(30).
       PROCEDURE DIVISION USING NETWORK RAND-NAME.
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-INPUTS
               PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
                   CALL RAND-NAME USING RANDOM-VALUE
                   COMPUTE WEIGHT-HIDDEN(I, J) = RANDOM-VALUE - 0.5
               END-PERFORM
           END-PERFORM
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-HIDDEN
               PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
                   CALL RAND-NAME USING RANDOM-VALUE
                   COMPUTE WEIGHT-OUTPUT(I, J) = RANDOM-VALUE - 0.5
               END-PERFORM
           END-PERFORM
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
               MOVE 0 TO BIAS-HIDDEN(J)
           END-PERFORM
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
               MOVE 0 TO BIAS-OUTPUT(J)
           END-PERFORM
           GOBACK.
       END PROGRAM NETWORK-INIT.

      *----------------------------------------------------------------
      * SIGMOID-VALUE = 1 / (1 + e ** -X)
      *
      * FUNCTION EXP is accurate but slow, so e ** -|X| is the product
      * of two table entries (whole part, 256ths) and a short series.
      *----------------------------------------------------------------
       IDENTIFICATION DIVISION.
       PROGRAM-ID. SIGMOID.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       01  TABLES-READY            PIC 9 VALUE 0.
       01  EXP-TABLES.
           05  EXP-WHOLE           PIC 9V9(17) COMP-5 OCCURS 41 TIMES.
           05  EXP-PART            PIC 9V9(17) COMP-5 OCCURS 256 TIMES.
       01  I                       BINARY-LONG UNSIGNED.
       01  WHOLE                   BINARY-LONG UNSIGNED.
       01  PART                    BINARY-LONG UNSIGNED.
       01  MAGNITUDE               PIC 99V9(16) COMP-5.
       01  H                       PIC V9(16) COMP-5.
       01  SERIES                  PIC 9V9(17) COMP-5.
       01  E                       PIC 9V9(17) COMP-5.
       LINKAGE SECTION.
       01  X                       PIC S99V9(16) COMP-5.
       01  SIGMOID-VALUE           PIC S99V9(16) COMP-5.
       PROCEDURE DIVISION USING X SIGMOID-VALUE.
           IF TABLES-READY = 0
               PERFORM VARYING I FROM 1 BY 1 UNTIL I > 41
                   COMPUTE EXP-WHOLE(I) ROUNDED =
                       FUNCTION EXP(1 - I)
               END-PERFORM
               PERFORM VARYING I FROM 1 BY 1 UNTIL I > 256
                   COMPUTE EXP-PART(I) ROUNDED =
                       FUNCTION EXP((1 - I) / 256)
               END-PERFORM
               MOVE 1 TO TABLES-READY
           END-IF

           IF X < 0
               COMPUTE MAGNITUDE = - X
           ELSE
               MOVE X TO MAGNITUDE
           END-IF
           IF MAGNITUDE > 40
               MOVE 0 TO E
           ELSE
               MOVE MAGNITUDE TO WHOLE
               COMPUTE PART = (MAGNITUDE - WHOLE) * 256
               COMPUTE H = MAGNITUDE - WHOLE - PART / 256
               COMPUTE SERIES ROUNDED = 1 - H * (120 - H * (60
                   - H * (20 - H * (5 - H)))) / 120
               COMPUTE E ROUNDED =
                   EXP-WHOLE(WHOLE + 1) * EXP-PART(PART + 1) * SERIES
           END-IF
           IF X < 0
               COMPUTE SIGMOID-VALUE ROUNDED = E / (1 + E)
           ELSE
               COMPUTE SIGMOID-VALUE ROUNDED = 1 / (1 + E)
           END-IF
           GOBACK.
       END PROGRAM SIGMOID.

      *----------------------------------------------------------------
      * Forward propagation. The prediction ends up in OUTPUT-VAL.
      * Inputs of 0 and 1 are common and need no multiplication.
      *----------------------------------------------------------------
       IDENTIFICATION DIVISION.
       PROGRAM-ID. NETWORK-PREDICT.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       01  I                       BINARY-LONG UNSIGNED.
       01  J                       BINARY-LONG UNSIGNED.
       01  WEIGHTED-SUMS.
           05  W-SUM               PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
       LINKAGE SECTION.
       01  NETWORK.
           COPY "network.cpy".
       01  INPUTS.
           05  INPUT-VAL           PIC S99V9(16) COMP-5
                                   OCCURS 256 TIMES.
       PROCEDURE DIVISION USING NETWORK INPUTS.
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
               MOVE BIAS-HIDDEN(J) TO W-SUM(J)
           END-PERFORM
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-INPUTS
               EVALUATE INPUT-VAL(I)
                   WHEN 0
                       CONTINUE
                   WHEN 1
                       PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
                           ADD WEIGHT-HIDDEN(I, J) TO W-SUM(J)
                       END-PERFORM
                   WHEN OTHER
                       PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
                           COMPUTE W-SUM(J) = W-SUM(J)
                               + INPUT-VAL(I) * WEIGHT-HIDDEN(I, J)
                       END-PERFORM
               END-EVALUATE
           END-PERFORM
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
               CALL "SIGMOID" USING W-SUM(J) HIDDEN-VAL(J)
           END-PERFORM

           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
               MOVE BIAS-OUTPUT(J) TO W-SUM(J)
               PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-HIDDEN
                   COMPUTE W-SUM(J) = W-SUM(J)
                       + HIDDEN-VAL(I) * WEIGHT-OUTPUT(I, J)
               END-PERFORM
               CALL "SIGMOID" USING W-SUM(J) OUTPUT-VAL(J)
           END-PERFORM
           GOBACK.
       END PROGRAM NETWORK-PREDICT.

      *----------------------------------------------------------------
      * One step of stochastic gradient descent (backpropagation).
      *----------------------------------------------------------------
       IDENTIFICATION DIVISION.
       PROGRAM-ID. NETWORK-TRAIN.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       01  I                       BINARY-LONG UNSIGNED.
       01  J                       BINARY-LONG UNSIGNED.
       01  W-SUM                   PIC S99V9(16) COMP-5.
       LINKAGE SECTION.
       01  NETWORK.
           COPY "network.cpy".
       01  INPUTS.
           05  INPUT-VAL           PIC S99V9(16) COMP-5
                                   OCCURS 256 TIMES.
       01  TARGETS.
           05  TARGET-VAL          PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
       01  LEARNING-RATE           PIC S99V9(16) COMP-5.
       PROCEDURE DIVISION USING NETWORK INPUTS TARGETS LEARNING-RATE.
           CALL "NETWORK-PREDICT" USING NETWORK INPUTS

      *    Compute all gradients before touching any weights.
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
               COMPUTE GRAD-OUTPUT(J) ROUNDED =
                   (OUTPUT-VAL(J) - TARGET-VAL(J))
                   * OUTPUT-VAL(J) * (1 - OUTPUT-VAL(J))
           END-PERFORM
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-HIDDEN
               MOVE 0 TO W-SUM
               PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
                   COMPUTE W-SUM = W-SUM
                       + GRAD-OUTPUT(J) * WEIGHT-OUTPUT(I, J)
               END-PERFORM
               COMPUTE GRAD-HIDDEN(I) ROUNDED =
                   W-SUM * HIDDEN-VAL(I) * (1 - HIDDEN-VAL(I))
           END-PERFORM

      *    From here on the gradients include the learning rate.
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
               COMPUTE GRAD-OUTPUT(J) ROUNDED =
                   GRAD-OUTPUT(J) * LEARNING-RATE
               SUBTRACT GRAD-OUTPUT(J) FROM BIAS-OUTPUT(J)
           END-PERFORM
           PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
               COMPUTE GRAD-HIDDEN(J) ROUNDED =
                   GRAD-HIDDEN(J) * LEARNING-RATE
               SUBTRACT GRAD-HIDDEN(J) FROM BIAS-HIDDEN(J)
           END-PERFORM

           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-HIDDEN
               PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-OUTPUTS
                   COMPUTE WEIGHT-OUTPUT(I, J) = WEIGHT-OUTPUT(I, J)
                       - GRAD-OUTPUT(J) * HIDDEN-VAL(I)
               END-PERFORM
           END-PERFORM
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-INPUTS
               EVALUATE INPUT-VAL(I)
                   WHEN 0
                       CONTINUE
                   WHEN 1
                       PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
                           SUBTRACT GRAD-HIDDEN(J)
                               FROM WEIGHT-HIDDEN(I, J)
                       END-PERFORM
                   WHEN OTHER
                       PERFORM VARYING J FROM 1 BY 1 UNTIL J > N-HIDDEN
                           COMPUTE WEIGHT-HIDDEN(I, J) =
                               WEIGHT-HIDDEN(I, J)
                               - GRAD-HIDDEN(J) * INPUT-VAL(I)
                       END-PERFORM
               END-EVALUATE
           END-PERFORM
           GOBACK.
       END PROGRAM NETWORK-TRAIN.
