[ Neural network subroutines for the EDSAC: a network with 2 inputs, ]
[ 2 hidden neurons and 6 outputs, trained by back propagation.       ]
[ Licensed under the MIT License.                                    ]
[ The store layout and the variables are described in main.e.        ]

[ ---------------------------------------------------------------- ]
[ DIV: QUO = NUM / DEN to 34 binary places, by restoring division. ]
[ Needs 0 <= NUM < DEN <= 1/2.                                      ]


T 56 K
G K
A 3 F
T 26 @
A 680 D              [num]
T 686 D              [rem]
T 684 D              [quotient = 0]
S 776 F              [c34]
T 0 F                [count -34]
[ loop: 7 ]
T 51 F
A 684 D              [quo]
L 0 D                [quotient times 2]
T 684 D              [quo]
A 686 D              [rem]
L 0 D                [remainder times 2]
S 682 D              [den]
G 20 @
T 686 D              [divisor goes: next bit is 1]
A 684 D              [quo]
A 730 D              [ulp]
T 684 D              [quo]
E 22 @
[ zero: 20 ]
A 682 D              [it does not: restore]
T 686 D              [rem]
[ next: 22 ]
A 0 F                [cnt]
A 773 F              [one]
U 0 F                [cnt]
G 7 @
[ exit: 26 ]
Z F                  [link]

[ ---------------------------------------------------------------- ]
[ SIG: SOUT = 1 / (1 + e to the -32 ZIN).                           ]
[ |x| = k ln 2 + r, e to the -r by Horner, then a division.          ]


T 83 K
G K
A 3 F
T 69 @
A 52 D               [zin]
E 6 @
T 44 D               [t1]
S 52 D               [|z|]
[ pos: 6 ]
U 688 D              [za]
L 8 F                [x 32: r, wrapping round, as a plain fraction]
T 690 D              [rr]
A 716 D              [half]
T 692 D              [scale = 1/2]
[ red: 11 ]
A 688 D              [za]
S 714 D              [ln2s]
G 22 @
T 688 D              [za]
A 690 D              [rr]
S 712 D              [ln2]
T 690 D              [rr]
A 692 D              [sc]
R 0 D                [scale / 2]
T 692 D              [sc]
E 11 @
[ redone: 22 ]
T 44 D               [t1]
A 716 D              [half]
T 694 D              [e/2 = 1/2]
A 788 F              [vtmp]
T 31 @               [start at 1/13]
S 777 F              [c12]
T 1 F                [cnt2]
[ horner: 29 ]
T 51 F
H 690 D              [rr]
[ vord: 31 ]
Z F                  [V 1/n]
Y F
T 44 D               [r/n]
H 44 D               [t1]
A 716 D              [half]
N 694 D              [eh]
Y F
T 694 D              [e/2 = 1/2 - (r/n) e/2]
A 31 @
S 774 F              [two]
T 31 @
A 1 F                [cnt2]
A 773 F              [one]
U 1 F                [cnt2]
G 29 @
H 690 D              [rr]
A 716 D              [half]
N 694 D              [eh]
Y F
T 694 D              [e to the -r, halved]
H 694 D              [eh]
V 692 D              [sc]
A 718 D              [quarter]
T 682 D              [(1 + e to the -|x|) / 4]
A 718 D              [quarter]
T 680 D              [num]
[ call: 57 ]
A 57 @
G 56 F               [sigmoid of |x|]
A 52 D               [zin]
G 64 @
T 44 D               [t1]
A 684 D              [quo]
E 68 @
[ neg: 64 ]
T 44 D               [t1]
A 716 D              [x negative: 1 - s]
S 684 D              [quo]
A 716 D              [half]
[ store: 68 ]
T 54 D               [sout]
[ exit: 69 ]
Z F

[ ---------------------------------------------------------------- ]
[ COPY: copy -CN long numbers. CSRC holds A src D, CDST T dst D.    ]


T 153 K
G K
A 3 F
T 19 @
A 768 F              [csrc]
T 7 @
A 769 F              [cdst]
T 8 @
[ top: 6 ]
T 51 F
[ src: 7 ]
Z F
[ dst: 8 ]
Z F
A 7 @
A 774 F              [two]
T 7 @
A 8 @
A 774 F              [two]
T 8 @
A 770 F              [cn]
A 773 F              [one]
U 770 F              [cn]
G 6 @
[ exit: 19 ]
Z F

[ ---------------------------------------------------------------- ]
[ UPD: double length W = W - X R, or W + X R.  Called with two      ]
[ parameters after the call: P w F (the high half of W) and the     ]
[ order N x D or V x D.  The multiplier register holds R.           ]


T 173 K
G K
A 3 F
U 45 @
A 774 F              [two]
T 44 @               [return after the two parameters]
A 45 @
A 829 F              [E m F becomes A m F]
U 9 @
A 773 F              [one]
T 11 @
[ p1: 9 ]
Z F
T 766 F              [first parameter: P w F]
[ p2: 11 ]
Z F
T 767 F              [second parameter: N x D or V x D]
A 766 F              [uwa]
A 784 F              [tad]
A 774 F              [two]
T 32 @
A 766 F              [uwa]
A 784 F              [tad]
T 36 @
A 767 F              [uxn]
T 37 @
A 766 F              [uwa]
A 785 F              [tud]
T 38 @
A 766 F              [uwa]
A 786 F              [tsd]
T 39 @
A 766 F              [uwa]
A 787 F              [ttd]
A 774 F              [two]
T 43 @
[ alo: 32 ]
Z F                  [low half]
R 1024 F
R 1024 F
R 256 F              [34 places right]
[ ahi: 36 ]
Z F                  [high half]
[ mul: 37 ]
Z F                  [subtract or add X R]
[ uhi: 38 ]
Z F                  [new high half]
[ shi: 39 ]
Z F
L 1024 F
L 1024 F
L 256 F
[ tlo: 43 ]
Z F                  [new low half]
[ exit: 44 ]
Z F
[ lk: 45 ]
Z F

[ ---------------------------------------------------------------- ]
[ RNG: CUR = CUR 16807 (modulo 2 to the 32) modulo 2147483647,      ]
[ and QUO = CUR / 2147483647.                                        ]


T 219 K
G K
A 3 F
T 25 @
H 700 D              [cur]
V 728 D              [k16807]
L 1024 F
L 1024 F
L 1024 F
L 0 D                [37 places: bit 31 of the product is now the sign]
R 2 F                [3 places back: the low 32 bits, signed]
E 11 @
A 718 D              [add 2 to the 32 if bit 31 was set]
[ mod: 11 ]
S 710 D              [w31]
A 730 D              [subtract 2147483647]
G 15 @
E 11 @
[ under: 15 ]
A 710 D              [w31]
S 730 D              [ulp]
U 700 D              [cur]
L 1 F
T 680 D              [num]
A 716 D              [half]
S 738 D              [fouru]
T 682 D              [2147483647 / 2 to the 32]
[ call: 23 ]
A 23 @
G 56 F               [div]
[ exit: 25 ]
Z F

[ ---------------------------------------------------------------- ]
[ HFWD: hidden neuron forward, in the work area at 4.               ]


T 245 K
G K
A 3 F
T 17 @
A 12 D               [bias]
H 702 D              [input 0 as 0 or 1/2, so add twice]
V 4 D
V 4 D
H 704 D              [xh1]
V 8 D
V 8 D
T 52 D               [zin]
[ call: 10 ]
A 10 @
G 83 F               [sig]
A 54 D               [sout]
U 16 D               [h]
R 8 F
Y F
T 18 D               [h/32]
[ exit: 17 ]
Z F

[ ---------------------------------------------------------------- ]
[ HBWD: hidden neuron gradient and update, in the work area at 4.   ]


T 263 K
G K
A 3 F
T 34 @
A 22 D
R 1024 F
R 1024 F
R 256 F
A 20 D               [sum of output gradients times weights]
L 4 F
Y F
T 44 D               [t1]
H 16 D
A 16 D
N 16 D
Y F
T 46 D               [h (1 - h)]
H 44 D               [t1]
V 46 D               [t2]
Y F
T 698 D              [gradient]
T 20 D
T 22 D               [clear the sum for the next step]
H 698 D              [gh]
[ c1: 22 ]
A 22 @
G 173 F              [weight from input 0]
P 4 F
N 706 D              [xe0]
[ c2: 26 ]
A 26 @
G 173 F              [weight from input 1]
P 8 F
N 708 D              [xe1]
[ c3: 30 ]
A 30 @
G 173 F              [bias]
P 12 F
N 722 D              [r16]
[ exit: 34 ]
Z F

[ ---------------------------------------------------------------- ]
[ OUT: output neuron, in the work area at 24.  Forward, then when    ]
[ training the gradient and updates, otherwise print the output.    ]


T 298 K
G K
A 3 F
T 57 @
H 872 D              [h0]
V 24 D
H 892 D              [h1]
V 28 D
Y F
A 32 D
T 52 D               [zin]
[ call: 9 ]
A 9 @
G 83 F               [sig]
A 54 D               [sout]
T 36 D               [o]
A 765 F              [train]
G 22 @
T 51 F
A 36 D
R 8 F
T 696 D              [pv]
[ pcall: 19 ]
A 19 @
G 421 F              [prn]
E 57 @
[ train: 22 ]
T 51 F
H 36 D
A 36 D
N 36 D
Y F
T 44 D               [o (1 - o)]
A 36 D
[ ys1: 29 ]
S 40 F               [target, set for each sample]
[ ys2: 30 ]
S 40 F
T 46 D               [o - y]
H 46 D               [t2]
V 44 D               [t1]
Y F
T 38 D               [gradient]
H 38 D
[ c1: 37 ]
A 37 @
G 173 F              [hidden 0 sum += gradient times weight]
P 876 F              [ghs0]
V 24 D
[ c2: 41 ]
A 41 @
G 173 F              [upd]
P 896 F              [ghs1]
V 28 D
[ c3: 45 ]
A 45 @
G 173 F              [weight from hidden 0]
P 24 F
N 874 D              [hs0]
[ c4: 49 ]
A 49 @
G 173 F              [weight from hidden 1]
P 28 F
N 894 D              [hs1]
[ c5: 53 ]
A 53 @
G 173 F              [bias]
P 32 F
N 720 D              [r32]
[ exit: 57 ]
Z F

[ ---------------------------------------------------------------- ]
[ PASS: for each of -PCN neuron blocks from PB, step PS: copy it to  ]
[ the work area PWK, obey the order PRT, and copy it back.           ]


T 356 K
G K
A 3 F
T 38 @
A 790 F              [pb]
T 796 F              [pbc]
A 792 F              [pcn]
T 797 F              [pcc]
A 795 F              [prt]
T 20 @
[ loop: 8 ]
T 51 F
A 796 F              [pbc]
A 784 F              [tad]
T 768 F              [csrc]
A 793 F              [pwk]
A 787 F              [ttd]
T 769 F              [cdst]
A 794 F              [psz]
T 770 F              [cn]
[ c1: 17 ]
A 17 @
G 153 F              [copy]
[ c2: 19 ]
A 19 @
[ rt: 20 ]
Z F                  [G routine F]
A 793 F              [pwk]
A 784 F              [tad]
T 768 F              [csrc]
A 796 F              [pbc]
A 787 F              [ttd]
T 769 F              [cdst]
A 794 F              [psz]
T 770 F              [cn]
[ c3: 29 ]
A 29 @
G 153 F              [copy]
A 796 F              [pbc]
A 791 F              [ps]
T 796 F              [pbc]
A 797 F              [pcc]
A 773 F              [one]
U 797 F              [pcc]
G 8 @
[ exit: 38 ]
Z F

[ ---------------------------------------------------------------- ]
[ HPASS: the hidden neurons forward. ]


T 395 K
G K
A 3 F
T 12 @
A 811 F              [phb]
T 790 F              [pb]
S 774 F              [two]
T 792 F              [pcn]
A 806 F              [c4]
T 793 F              [pwk]
A 814 F              [ghf]
T 795 F              [prt]
[ c: 10 ]
A 10 @
G 356 F              [pass]
[ exit: 12 ]
Z F

[ ---------------------------------------------------------------- ]
[ OPASS: the output neurons. ]


T 408 K
G K
A 3 F
T 12 @
A 812 F              [pob]
T 790 F              [pb]
S 807 F              [c6]
T 792 F              [pcn]
A 813 F              [pow]
T 793 F              [pwk]
A 815 F              [gout]
T 795 F              [prt]
[ c: 10 ]
A 10 @
G 356 F              [pass]
[ exit: 12 ]
Z F
