[ Teleprinter subroutines for the EDSAC.                            ]
[ Licensed under the MIT License.                                    ]
[ ---------------------------------------------------------------- ]
[ PRN: print PV (held divided by 32) with -PNDEC decimals, rounded  ]
[ by PRND.  A space, then a sign or space unless PSGN is negative.  ]


T 421 K
G K
A 3 F
T 57 @
O 780 F              [figs]
O 781 F              [space]
A 771 F              [psgn]
G 15 @
A 696 D              [pv]
G 11 @
T 50 D               [jnk]
O 781 F              [space]
E 15 @
[ neg: 11 ]
T 50 D               [jnk]
S 696 D              [pv]
T 696 D              [pv]
O 782 F              [minus]
[ nosign: 15 ]
T 51 F
A 696 D              [pv]
A 732 D              [prnd]
T 696 D              [pv]
T 2 F                [dig]
[ int: 20 ]
A 696 D              [pv]
S 720 D              [r32]
G 28 @
T 696 D              [pv]
A 2 F                [dig]
A 778 F              [qword]
T 2 F                [dig]
E 20 @
[ intdone: 28 ]
T 50 D               [jnk]
O 2 F                [dig]
O 783 F              [dot]
A 696 D              [pv]
L 8 F                [the fraction]
T 696 D              [pv]
A 772 F              [pndec]
T 764 F              [pcnt]
T 2 F                [dig]
[ dec: 37 ]
T 51 F
H 696 D              [pv]
V 726 D              [fraction times 10/16]
[ sub: 40 ]
S 722 D              [r16]
G 48 @
T 48 D               [t3]
A 2 F                [dig]
A 778 F              [qword]
T 2 F                [dig]
A 48 D               [t3]
E 40 @
[ subdone: 48 ]
A 722 D              [r16]
L 4 F
T 696 D              [pv]
O 2 F                [dig]
T 2 F                [dig]
A 764 F              [pcnt]
A 773 F              [one]
U 764 F              [pcnt]
G 37 @
[ exit: 57 ]
Z F

[ ---------------------------------------------------------------- ]
[ TXT: copy characters from the tape to the teleprinter up to Z.    ]


T 479 K
G K
A 3 F
T 14 @
[ loop: 2 ]
I 789 F              [tch]
A 789 F              [tch]
L 1024 F
U 789 F              [tch]
S 779 F              [zwd]
G 10 @
S 775 F              [unit]
G 13 @
[ print: 10 ]
T 51 F
O 789 F              [tch]
E 2 @
[ done: 13 ]
T 51 F
[ exit: 14 ]
Z F

[ ---------------------------------------------------------------- ]
[ PROW: print -RC numbers from RB, step PS.                          ]


T 494 K
G K
A 3 F
T 17 @
A 798 F              [rb]
A 784 F              [tad]
T 6 @
[ top: 5 ]
T 51 F
[ get: 6 ]
Z F
T 696 D              [pv]
[ c1: 8 ]
A 8 @
G 421 F              [prn]
A 6 @
A 791 F              [ps]
T 6 @
A 799 F              [rc]
A 773 F              [one]
U 799 F              [rc]
G 5 @
[ exit: 17 ]
Z F
