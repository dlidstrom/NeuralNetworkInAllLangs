C     LICENSED UNDER THE MIT LICENSE.
C
C     TEACHES A NETWORK XOR, XNOR, OR, AND, NOR AND NAND.
C
      DOUBLE PRECISION WH(2,2),BH(2),WO(2,6),BO(6),H(2),Y(6),GRADH(2),
     1                 GRADO(6),X(2,4),T(6,4),RNDNUM
      EXTERNAL RNDNUM
C     THE FOUR CASES, AND FOR EACH THE TARGETS XOR XNOR OR AND NOR NAND
      DATA X /0.0D0,0.0D0, 0.0D0,1.0D0, 1.0D0,0.0D0, 1.0D0,1.0D0/
      DATA T /0.0D0,1.0D0,0.0D0,0.0D0,1.0D0,1.0D0,
     1        1.0D0,0.0D0,1.0D0,0.0D0,0.0D0,1.0D0,
     2        1.0D0,0.0D0,1.0D0,0.0D0,0.0D0,1.0D0,
     3        0.0D0,1.0D0,1.0D0,1.0D0,0.0D0,0.0D0/
C
      CALL NINIT (2,2,6,WH,BH,WO,BO,RNDNUM)
      DO 10 ITER = 1, 4000
      K = MOD(ITER - 1, 4) + 1
   10 CALL NTRAIN (2,2,6,WH,BH,WO,BO,X(1,K),T(1,K),1.0D0,H,Y,GRADH,
     1             GRADO)
C
      WRITE (6,100) 4000
      WRITE (6,110)
      DO 20 K = 1, 4
      CALL NPRED (2,2,6,WH,BH,WO,BO,X(1,K),H,Y)
      I1 = IDINT(X(1,K))
      I2 = IDINT(X(2,K))
   20 WRITE (6,120) I1, I2, (Y(J), J = 1, 6)
      WRITE (6,130)
      DO 30 I = 1, 2
   30 WRITE (6,200) (WH(I,J), J = 1, 2)
      WRITE (6,140)
      WRITE (6,200) (BH(J), J = 1, 2)
      WRITE (6,150)
      DO 40 J = 1, 2
   40 WRITE (6,210) (WO(J,K), K = 1, 6)
      WRITE (6,160)
      WRITE (6,210) (BO(K), K = 1, 6)
      STOP
C
  100 FORMAT (13HResult after ,I4,11H iterations)
  110 FORMAT (41H        XOR  XNOR    OR   AND   NOR  NAND)
  120 FORMAT (I1,1H,,I1,2H =,6F6.3)
  130 FORMAT (15Hweights hidden:)
  140 FORMAT (14Hbiases hidden:)
  150 FORMAT (15Hweights output:)
  160 FORMAT (14Hbiases output:)
  200 FORMAT (2F10.6)
  210 FORMAT (6F10.6)
      END
