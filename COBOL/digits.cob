      * Licensed under the MIT License.
      *
      * Learns to recognize the Semeion handwritten digits.
      * Usage: digits <file> <hidden neurons> <epochs> <learning rate>
       IDENTIFICATION DIVISION.
       PROGRAM-ID. DIGITS.
       ENVIRONMENT DIVISION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
           SELECT SEMEION-FILE ASSIGN TO DYNAMIC FILE-PATH
               ORGANIZATION IS LINE SEQUENTIAL
               FILE STATUS IS SEMEION-STATUS.
       DATA DIVISION.
       FILE SECTION.
      * Pixels look like "0.0000 " or "1.0000 ", labels like "0 ".
       FD  SEMEION-FILE.
       01  SEMEION-RECORD.
           05  OCCURS 256 TIMES.
               10  FILE-PIXEL      PIC 9.
               10  FILLER          PIC X(6).
           05  OCCURS 10 TIMES.
               10  FILE-LABEL      PIC 9.
               10  FILLER          PIC X.
           05  FILLER              PIC X(10).
       WORKING-STORAGE SECTION.
       78  MAX-ITEMS               VALUE 2000.
       01  FILE-PATH               PIC X(255).
       01  SEMEION-STATUS          PIC XX.
       01  ARGUMENT                PIC X(20).
       01  EPOCHS                  BINARY-LONG UNSIGNED.
       01  LEARNING-RATE           PIC S99V9(16) COMP-5.
       01  RAND-NAME               PIC X(30) VALUE "SIMPLE-RAND".
       01  RANDOM-VALUE            PIC S99V9(16) COMP-5.
       01  NETWORK.
           COPY "network.cpy".
       01  ITEMS.
           05  ITEM                OCCURS MAX-ITEMS TIMES.
               10  ITEM-INPUTS.
                   15  PIXEL       PIC S99V9(16) COMP-5
                                   OCCURS 256 TIMES.
               10  ITEM-TARGETS.
                   15  TARGET      PIC S99V9(16) COMP-5 OCCURS 32 TIMES.
               10  ITEM-DIGIT      BINARY-LONG UNSIGNED.
      * Shuffling moves these item numbers, not the items themselves.
       01  SHUFFLED.
           05  PICK                BINARY-LONG UNSIGNED
                                   OCCURS MAX-ITEMS TIMES.
       01  N-ITEMS                 BINARY-LONG UNSIGNED VALUE 0.
       01  EPOCH                   BINARY-LONG UNSIGNED.
       01  I                       BINARY-LONG UNSIGNED.
       01  J                       BINARY-LONG UNSIGNED.
       01  K                       BINARY-LONG UNSIGNED.
       01  C                       BINARY-LONG UNSIGNED.
       01  BEST                    BINARY-LONG UNSIGNED.
       01  CORRECT                 BINARY-LONG UNSIGNED.
       01  CONFIDENCE              PIC 9(5)V9(13) COMP-5.
       01  SHOW-ACCURACY           PIC ZZ9.999.
       01  SHOW-CONFIDENCE         PIC ZZ9.999.
       01  SHOW-CORRECT            PIC ZZZ9.
       01  SHOW-ITEMS              PIC ZZZ9.
       01  SHOW-DIGIT              PIC 9.
       01  PICTURE-LINE            PIC X(16).

       PROCEDURE DIVISION.
       MAIN-PARAGRAPH.
           PERFORM READ-ARGUMENTS
           PERFORM READ-ITEMS
           CALL "NETWORK-INIT" USING NETWORK RAND-NAME
           PERFORM VARYING EPOCH FROM 1 BY 1 UNTIL EPOCH > EPOCHS
               PERFORM SHUFFLE-ITEMS
               PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-ITEMS
                   MOVE PICK(I) TO K
                   CALL "NETWORK-TRAIN" USING NETWORK ITEM-INPUTS(K)
                       ITEM-TARGETS(K) LEARNING-RATE
               END-PERFORM
               PERFORM REPORT-ACCURACY
           END-PERFORM
           PERFORM PREDICT-ONE-ITEM
           STOP RUN.

       READ-ARGUMENTS.
           ACCEPT I FROM ARGUMENT-NUMBER
           IF I NOT = 4
               DISPLAY "Usage: digits <file> <hidden neurons> "
                   "<epochs> <learning rate>"
               STOP RUN RETURNING 1
           END-IF
           MOVE 256 TO N-INPUTS
           MOVE 10 TO N-OUTPUTS
           ACCEPT FILE-PATH FROM ARGUMENT-VALUE
           ACCEPT ARGUMENT FROM ARGUMENT-VALUE
           COMPUTE N-HIDDEN = FUNCTION NUMVAL(ARGUMENT)
           ACCEPT ARGUMENT FROM ARGUMENT-VALUE
           COMPUTE EPOCHS = FUNCTION NUMVAL(ARGUMENT)
           ACCEPT ARGUMENT FROM ARGUMENT-VALUE
           COMPUTE LEARNING-RATE = FUNCTION NUMVAL(ARGUMENT)
           IF N-HIDDEN < 1 OR N-HIDDEN > 32
               DISPLAY "Hidden neurons must be 1 to 32"
               STOP RUN RETURNING 1
           END-IF.

       READ-ITEMS.
           OPEN INPUT SEMEION-FILE
           IF SEMEION-STATUS NOT = "00"
               DISPLAY "Cannot open " FUNCTION TRIM(FILE-PATH)
               STOP RUN RETURNING 1
           END-IF
           PERFORM UNTIL N-ITEMS = MAX-ITEMS
               READ SEMEION-FILE
                   AT END EXIT PERFORM
               END-READ
               ADD 1 TO N-ITEMS
               MOVE N-ITEMS TO PICK(N-ITEMS)
               PERFORM VARYING C FROM 1 BY 1 UNTIL C > 256
                   MOVE FILE-PIXEL(C) TO PIXEL(N-ITEMS, C)
               END-PERFORM
               PERFORM VARYING C FROM 1 BY 1 UNTIL C > 10
                   MOVE FILE-LABEL(C) TO TARGET(N-ITEMS, C)
                   IF FILE-LABEL(C) = 1
                       MOVE C TO ITEM-DIGIT(N-ITEMS)
                   END-IF
               END-PERFORM
           END-PERFORM
           CLOSE SEMEION-FILE.

       SHUFFLE-ITEMS.
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-ITEMS
               CALL RAND-NAME USING RANDOM-VALUE
               COMPUTE J = RANDOM-VALUE * N-ITEMS
               ADD 1 TO J
               MOVE PICK(I) TO K
               MOVE PICK(J) TO PICK(I)
               MOVE K TO PICK(J)
           END-PERFORM.

       FIND-BEST.
           MOVE 1 TO BEST
           PERFORM VARYING C FROM 2 BY 1 UNTIL C > N-OUTPUTS
               IF OUTPUT-VAL(C) >= OUTPUT-VAL(BEST)
                   MOVE C TO BEST
               END-IF
           END-PERFORM.

       REPORT-ACCURACY.
           MOVE 0 TO CORRECT CONFIDENCE
           PERFORM VARYING I FROM 1 BY 1 UNTIL I > N-ITEMS
               CALL "NETWORK-PREDICT" USING NETWORK ITEM-INPUTS(I)
               PERFORM FIND-BEST
               ADD OUTPUT-VAL(BEST) TO CONFIDENCE
               IF BEST = ITEM-DIGIT(I)
                   ADD 1 TO CORRECT
               END-IF
           END-PERFORM
           COMPUTE SHOW-ACCURACY ROUNDED = 100 * CORRECT / N-ITEMS
           COMPUTE SHOW-CONFIDENCE ROUNDED = 100 * CONFIDENCE / N-ITEMS
           MOVE CORRECT TO SHOW-CORRECT
           MOVE N-ITEMS TO SHOW-ITEMS
           DISPLAY "accuracy: " FUNCTION TRIM(SHOW-ACCURACY) " % ("
               FUNCTION TRIM(SHOW-CORRECT) "/"
               FUNCTION TRIM(SHOW-ITEMS) "), avg confidence: "
               FUNCTION TRIM(SHOW-CONFIDENCE) " %".

       PREDICT-ONE-ITEM.
           MOVE PICK(11) TO K
           PERFORM VARYING I FROM 0 BY 16 UNTIL I = 256
               MOVE SPACES TO PICTURE-LINE
               PERFORM VARYING J FROM 1 BY 1 UNTIL J > 16
                   IF PIXEL(K, I + J) = 1
                       MOVE "*" TO PICTURE-LINE(J:1)
                   END-IF
               END-PERFORM
               DISPLAY PICTURE-LINE
           END-PERFORM
           CALL "NETWORK-PREDICT" USING NETWORK ITEM-INPUTS(K)
           PERFORM FIND-BEST
           DISPLAY "Prediction (output from network for the above "
               "input):"
           PERFORM VARYING C FROM 1 BY 1 UNTIL C > N-OUTPUTS
               COMPUTE SHOW-DIGIT = C - 1
               COMPUTE SHOW-CONFIDENCE ROUNDED = 100 * OUTPUT-VAL(C)
               DISPLAY SHOW-DIGIT ":" SHOW-CONFIDENCE " %" NO ADVANCING
               IF C = BEST
                   DISPLAY " <-- best prediction"
               ELSE
                   DISPLAY X"0A" NO ADVANCING
               END-IF
           END-PERFORM.
       END PROGRAM DIGITS.
