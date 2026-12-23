[ Neural network for the logical functions, for the EDSAC.          ]
[ Licensed under the MIT License.                                    ]
[                                                                    ]
[ A network with 2 inputs, 2 hidden neurons and 6 outputs learns     ]
[ XOR, XNOR, OR, AND, NOR and NAND by 4000 steps of back propagation, ]
[ the same computation as the other implementations here.  The tapes ]
[ neural.e and print.e hold the subroutines; this tape holds the     ]
[ master routine, the variables and, after the program, the captions. ]
[ The Makefile joins them for Initial Orders 2.                      ]
[                                                                    ]
[ Numbers.  The EDSAC computes with fractions between -1 and 1.  A   ]
[ long number is 35 bits: a sign and 34 binary places.  Weights,     ]
[ biases and neuron inputs are held divided by 32, and every weight  ]
[ and bias is kept in two long numbers, the upper 35 bits and the    ]
[ next 34, so that the small updates of training are not lost.      ]
[ Activations and gradients are plain fractions.  e to the power -x  ]
[ is found by range reduction and a Horner series, and the sigmoid   ]
[ by long division.                                                  ]
[                                                                    ]
[ Store layout.                                                      ]
[     0 -    2   counters                                            ]
[     4 -   23   hidden neuron work area   (the initial orders are   ]
[    24 -   43   output neuron work area    not needed once the      ]
[    44 -   55   working long numbers       program is in)           ]
[    56 -  679   subroutines and master routine                      ]
[   680 -  859   variables, constants and tables                     ]
[   860 -  899   two hidden neuron blocks of 20 locations            ]
[   900 - 1019   six output neuron blocks of 20 locations            ]
[                                                                    ]
[ Hidden block: weight from input 0 (high and low halves), weight    ]
[ from input 1, bias, activation h, h/32, and the sum of the output  ]
[ gradients times their weights.  Output block: weights from hidden  ]
[ 0 and 1, bias, activation, gradient, the targets for four samples. ]

[ ---------------------------------------------------------------- ]
[ SETS: set up the next sample from the table at SP.                ]


T 512 K
G K
A 3 F
T 26 @
A 800 F              [sp]
T 4 @
[ g1: 4 ]
Z F
T 703 F              [input 0]
A 4 @
A 773 F              [one]
T 9 @
[ g2: 9 ]
Z F
T 705 F              [input 1]
A 9 @
A 773 F              [one]
T 14 @
[ g3: 14 ]
Z F
U 327 F              [the order that subtracts the target]
T 328 F              [out ys2]
H 702 D              [xh0]
V 724 D              [r8]
T 706 D              [input / 16]
H 704 D              [xh1]
V 724 D              [r8]
T 708 D              [xe1]
A 800 F              [sp]
A 801 F              [three]
T 800 F              [sp]
[ exit: 26 ]
Z F

[ ---------------------------------------------------------------- ]
[ Master routine.                                                    ]


T 539 K
G K
A 712 D              [ln 2 / 32]
R 8 F
T 714 D              [ln2s]
A 720 D              [1/n for n = 2 to 13]
T 682 D              [den]
A 808 F              [tinv]
T 18 @
S 777 F              [c12]
T 802 F              [mc]
[ inv: 9 ]
T 51 F
A 682 D              [den]
A 720 D              [r32]
T 682 D              [den]
A 720 D              [r32]
T 680 D              [num]
[ ci: 15 ]
A 15 @
G 56 F               [div]
A 684 D              [quo]
[ tinv: 18 ]
Z F
A 18 @
A 774 F              [two]
T 18 @
A 802 F              [mc]
A 773 F              [one]
U 802 F              [mc]
G 9 @
A 809 F              [random initial weights]
T 31 @
S 804 F              [c16]
T 802 F              [mc]
[ winit: 30 ]
T 51 F
[ fetch: 31 ]
Z F                  [A table F]
T 44 @               [the address of the next weight]
A 31 @
A 773 F              [one]
T 31 @
[ cr: 36 ]
A 36 @
G 219 F              [rng]
A 716 D              [half]
S 684 D              [quo]
T 44 D               [t1]
H 720 D              [r32]
[ cu: 42 ]
A 42 @
G 173 F              [weight = (random - 1/2) / 32]
[ wt: 44 ]
Z F
N 44 D
A 802 F              [mc]
A 773 F              [one]
U 802 F              [mc]
G 30 @
S 773 F              [training]
T 765 F              [train]
S 805 F              [c1000]
T 802 F              [mc]
[ epoch: 54 ]
T 51 F
A 810 F              [stab]
T 800 F              [sp]
S 806 F              [c4]
T 803 F              [mc2]
[ sample: 59 ]
T 51 F
[ cs: 60 ]
A 60 @
G 512 F              [sets]
[ p1: 62 ]
A 62 @
G 395 F              [hidden neurons forward]
[ p2: 64 ]
A 64 @
G 408 F              [output neurons, gradients and updates]
A 811 F              [hidden neurons backward]
T 790 F              [pb]
S 774 F              [two]
T 792 F              [pcn]
A 806 F              [c4]
T 793 F              [pwk]
A 816 F              [ghb]
T 795 F              [prt]
[ p3: 74 ]
A 74 @
G 356 F              [pass]
A 803 F              [mc2]
A 773 F              [one]
U 803 F              [mc2]
G 59 @
A 802 F              [mc]
A 773 F              [one]
U 802 F              [mc]
G 54 @
T 765 F              [printing: TRAIN = 0]
S 773 F              [one]
T 771 F              [no sign]
A 736 D              [prnd3]
T 732 D              [prnd]
S 801 F              [three]
T 772 F              [pndec]
A 810 F              [stab]
T 800 F              [sp]
S 806 F              [c4]
T 803 F              [mc2]
[ row: 95 ]
T 51 F
[ t1: 96 ]
A 96 @
G 479 F              [the caption and inputs]
[ s1: 98 ]
A 98 @
G 512 F              [sets]
[ h1: 100 ]
A 100 @
G 395 F              [hpass]
[ o1: 102 ]
A 102 @
G 408 F              [prints the six outputs]
A 803 F              [mc2]
A 773 F              [one]
U 803 F              [mc2]
G 95 @
T 771 F              [the weights: signed, 6 decimals]
A 734 D              [prnd6]
T 732 D              [prnd]
S 807 F              [c6]
T 772 F              [pndec]
A 830 F              [rtab]
T 120 @
S 807 F              [c6]
T 803 F              [mc2]
[ rows: 117 ]
T 51 F
[ t2: 118 ]
A 118 @
G 479 F              [txt]
[ rb: 120 ]
Z F                  [A table F: P first F]
T 798 F              [rb]
A 120 @
A 773 F              [one]
T 125 @
[ rc: 125 ]
Z F                  [the count]
T 799 F              [rc]
A 125 @
A 773 F              [one]
T 120 @
[ pr: 130 ]
A 130 @
G 494 F              [prow]
A 803 F              [mc2]
A 773 F              [one]
U 803 F              [mc2]
G 117 @
[ t3: 136 ]
A 136 @
G 479 F              [txt]
O 781 F              [print the last character]
Z F

[ ---------------------------------------------------------------- ]
[ Variables and constants.  Long numbers: low half, then high half. ]


T 680 K
[ num = 680 ]
P F
P F
[ den = 682 ]
P F
P F
[ quo = 684 ]
P F
P F
[ rem = 686 ]
P F
P F
[ za = 688 ]
P F
P F
[ rr = 690 ]
P F
P F
[ sc = 692 ]
P F
P F
[ eh = 694 ]
P F
P F
[ pv = 696 ]
P F
P F
[ gh = 698 ]
P F
P F
[ cur = 700 ]
P 0 D                [random number state, starts at 1]
P F
[ xh0 = 702 ]
P F                  [input 0 as 0 or 1/2]
[ xh0h = 703 ]
P F
[ xh1 = 704 ]
P F
[ xh1h = 705 ]
P F
[ xe0 = 706 ]
P F                  [input 0 / 16]
P F
[ xe1 = 708 ]
P F
P F
[ w31 = 710 ]
P F                  [2 to the 31]
W F
[ ln2 = 712 ]
T 2031 D             [ln 2 = 0.693147180560]
# 185 F
[ ln2s = 714 ]
P F                  [ln 2 / 32, set at the start]
P F
[ half = 716 ]
P F                  [1/2]
I F
[ quarter = 718 ]
P F                  [1/4]
R F
[ r32 = 720 ]
P F                  [1/32]
P 1024 F
[ r16 = 722 ]
P F                  [1/16]
Q F
[ r8 = 724 ]
P F                  [1/8]
W F
[ ten16 = 726 ]
P F                  [10/16]
J F
[ k16807 = 728 ]
R 211 D              [16807 units]
P F
[ ulp = 730 ]
P 0 D                [one unit, 2 to the -34]
P F
[ prnd = 732 ]
P F
P F
[ prnd6 = 734 ]
P 134 F              [0.0000005 / 32]
P F
[ prnd3 = 736 ]
Q 1097 D             [0.0005 / 32]
P 0 D
[ fouru = 738 ]
P 2 F                [four units]
P F
[ inv = 740 ]
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
[ inv13 = 762 ]
P F
P F
[ pcnt = 764 ]
P F
[ train = 765 ]
P F
[ uwa = 766 ]
P F
[ uxn = 767 ]
P F
[ csrc = 768 ]
P F
[ cdst = 769 ]
P F
[ cn = 770 ]
P F
[ psgn = 771 ]
P F
[ pndec = 772 ]
P F
[ one = 773 ]
P 1 F
[ two = 774 ]
P 2 F
[ unit = 775 ]
P 0 D
[ c34 = 776 ]
P 34 F
[ c12 = 777 ]
P 12 F
[ qword = 778 ]
Q F
[ zwd = 779 ]
Z F
[ figs = 780 ]
# F
[ space = 781 ]
! F
[ minus = 782 ]
A F
[ dot = 783 ]
M F
[ tad = 784 ]
A 0 D
[ tud = 785 ]
U 0 D
[ tsd = 786 ]
S 0 D
[ ttd = 787 ]
T 0 D
[ vtmp = 788 ]
V 762 D              [inv13]
[ tch = 789 ]
P F
[ pb = 790 ]
P F
[ ps = 791 ]
P 20 F
[ pcn = 792 ]
P F
[ pwk = 793 ]
P F
[ psz = 794 ]
V 2038 F             [-10]
[ prt = 795 ]
P F
[ pbc = 796 ]
P F
[ pcc = 797 ]
P F
[ rb = 798 ]
P F
[ rc = 799 ]
P F
[ sp = 800 ]
P F
[ three = 801 ]
P 3 F
[ mc = 802 ]
P F
[ mc2 = 803 ]
P F
[ c16 = 804 ]
P 16 F
[ c1000 = 805 ]
P 1000 F
[ c4 = 806 ]
P 4 F
[ c6 = 807 ]
P 6 F
[ tinv = 808 ]
T 740 D              [inv]
[ wtab = 809 ]
A 843 F              [wtable]
[ stab = 810 ]
A 817 F              [stable]
[ phb = 811 ]
P 860 F              [hb0]
[ pob = 812 ]
P 900 F              [ob0]
[ pow = 813 ]
P 24 F
[ ghf = 814 ]
G 245 F              [hfwd]
[ gout = 815 ]
G 298 F              [out]
[ ghb = 816 ]
G 263 F              [hbwd]
[ stable = 817 ]
P F
P F
S 40 F
P F
I F
S 41 F
I F
P F
S 42 F
I F
I F
S 43 F
[ lwd = 829 ]
L F
[ rtab = 830 ]
A 831 F              [rtable]
[ rtable = 831 ]
P 860 F              [hb0]
V 2046 F
P 864 F              [hb0w1]
V 2046 F
P 868 F              [hb0b]
V 2046 F
P 900 F              [ob0]
V 2042 F
P 904 F              [ob0w1]
V 2042 F
P 908 F              [ob0b]
V 2042 F
[ wtable = 843 ]
P 860 F              [hb0]
P 880 F              [hb1]
P 864 F              [hb0w1]
P 884 F              [hb1w1]
P 900 F              [ob0]
P 920 F              [ob1]
P 940 F              [ob2]
P 960 F              [ob3]
P 980 F              [ob4]
P 1000 F             [ob5]
P 904 F              [ob0w1]
P 924 F              [ob1w1]
P 944 F              [ob2w1]
P 964 F              [ob3w1]
P 984 F              [ob4w1]
P 1004 F             [ob5w1]

P F                  [to an even location]
[ Hidden neuron blocks. ]
[ hb0 = 860 ]
P F
P F
P F
P F
[ hb0w1 = 864 ]
P F
P F
P F
P F
[ hb0b = 868 ]
P F
P F
P F
P F
[ h0 = 872 ]
P F
P F
[ hs0 = 874 ]
P F
P F
[ ghs0 = 876 ]
P F
P F
P F
P F
[ hb1 = 880 ]
P F
P F
P F
P F
[ hb1w1 = 884 ]
P F
P F
P F
P F
[ hb1b = 888 ]
P F
P F
P F
P F
[ h1 = 892 ]
P F
P F
[ hs1 = 894 ]
P F
P F
[ ghs1 = 896 ]
P F
P F
P F
P F

[ Output neuron blocks: XOR, XNOR, OR, AND, NOR, NAND. ]
[ ob0 = 900 ]
P F
P F
P F
P F
[ ob0w1 = 904 ]
P F
P F
P F
P F
[ ob0b = 908 ]
P F
P F
P F
P F
P F
P F
P F
P F
P F
I F
I F
P F
[ ob1 = 920 ]
P F
P F
P F
P F
[ ob1w1 = 924 ]
P F
P F
P F
P F
[ ob1b = 928 ]
P F
P F
P F
P F
P F
P F
P F
P F
I F
P F
P F
I F
[ ob2 = 940 ]
P F
P F
P F
P F
[ ob2w1 = 944 ]
P F
P F
P F
P F
[ ob2b = 948 ]
P F
P F
P F
P F
P F
P F
P F
P F
P F
I F
I F
I F
[ ob3 = 960 ]
P F
P F
P F
P F
[ ob3w1 = 964 ]
P F
P F
P F
P F
[ ob3b = 968 ]
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
P F
I F
[ ob4 = 980 ]
P F
P F
P F
P F
[ ob4w1 = 984 ]
P F
P F
P F
P F
[ ob4b = 988 ]
P F
P F
P F
P F
P F
P F
P F
P F
I F
P F
P F
P F
[ ob5 = 1000 ]
P F
P F
P F
P F
[ ob5w1 = 1004 ]
P F
P F
P F
P F
[ ob5b = 1008 ]
P F
P F
P F
P F
P F
P F
P F
P F
I F
I F
I F
P F

E 539 K P F

[ The captions, copied to the teleprinter by TXT.  Z ends each one.  ]
[ ! is a space, & a line feed, * letter shift and # figure shift.    ]
[ In figure shift P is 0, Q 1, R 4, N a comma, V = and C a colon.    ]

*RESULT!AFTER!#RPPP!*ITERATIONS&
!!!!!!!!XOR!!XNOR!!!!OR!!!AND!!!NOR!!NAND&
#PNP!VZ
&PNQ!VZ
&QNP!VZ
&QNQ!VZ
&*WEIGHTS!HIDDEN#C&Z
&Z
&*BIASES!HIDDEN#C&Z
&*WEIGHTS!OUTPUT#C&Z
&Z
&*BIASES!OUTPUT#C&Z
&Z
