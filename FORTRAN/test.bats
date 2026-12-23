setup() {
    make
}

@test "xor" {
    run ./build/main
    printf 'Lines:\n'
    printf 'lines %s\n' "${lines[@]}" >&2
    printf 'output %s\n' "${output[@]}" >&2
    [ "${lines[0]}" = "Result after 4000 iterations" ]
    [ "${lines[1]}" = "        XOR  XNOR    OR   AND   NOR  NAND" ]
    [ "${lines[2]}" = "0,0 = 0.038 0.962 0.038 0.001 0.963 0.999" ]
    [ "${lines[3]}" = "0,1 = 0.961 0.039 0.970 0.026 0.029 0.974" ]
    [ "${lines[4]}" = "1,0 = 0.961 0.039 0.970 0.026 0.030 0.974" ]
    [ "${lines[5]}" = "1,1 = 0.049 0.952 0.994 0.956 0.006 0.044" ]
    [ "${lines[6]}" = "weights hidden:" ]
    [[ "${lines[7]}" =~ '-5.942533 -7.053490' ]]
    [[ "${lines[8]}" =~ '-5.938492 -7.080670' ]]
    [ "${lines[9]}" = "biases hidden:" ]
    [[ "${lines[10]}" =~ '8.660800  3.181028' ]]
    [ "${lines[11]}" = "weights output:" ]
    [[ "${lines[12]}" =~ '7.028475 -7.038526 -1.730834 -7.403271  1.558926  7.390187' ]]
    [[ "${lines[13]}" =~ '-7.310426  7.321119 -7.038799 -2.800220  7.071517  3.219192' ]]
    [ "${lines[14]}" = "biases output:" ]
    [[ "${lines[15]}" =~ '-3.245795  3.250424  5.246738  3.363781 -5.097047 -3.361940' ]]
}

@test "digits" {
    # A control card (hidden neurons, epochs, learning rate), then the data
    run bash -c "(printf '   14   10       0.5\\n'; cat ../semeion.data) | ./build/digits"
    printf 'Lines:\n'
    printf 'lines %s\n' "${lines[@]}" >&2
    printf 'output %s\n' "${output[@]}" >&2
    [ "${lines[0]}" = "accuracy: 85.876 % (1368/1593), avg confidence: 68.060 %" ]
    [ "${lines[1]}" = "accuracy: 91.965 % (1465/1593), avg confidence: 78.090 %" ]
    [ "${lines[2]}" = "accuracy: 95.041 % (1514/1593), avg confidence: 84.804 %" ]
    [ "${lines[3]}" = "accuracy: 96.673 % (1540/1593), avg confidence: 86.184 %" ]
    [ "${lines[4]}" = "accuracy: 97.552 % (1554/1593), avg confidence: 88.259 %" ]
    [ "${lines[5]}" = "accuracy: 98.242 % (1565/1593), avg confidence: 90.609 %" ]
    [ "${lines[6]}" = "accuracy: 98.745 % (1573/1593), avg confidence: 92.303 %" ]
    [ "${lines[7]}" = "accuracy: 98.870 % (1575/1593), avg confidence: 93.385 %" ]
    [ "${lines[8]}" = "accuracy: 98.870 % (1575/1593), avg confidence: 93.261 %" ]
    [ "${lines[9]}" = "accuracy: 99.121 % (1579/1593), avg confidence: 94.304 %" ]
    [ "${lines[10]}" = "        ******* " ]
    [ "${lines[11]}" = "     ****** *** " ]
    [ "${lines[12]}" = "  ******     ** " ]
    [ "${lines[13]}" = " *****      ****" ]
    [ "${lines[14]}" = "****      ***** " ]
    [ "${lines[15]}" = "***       ***   " ]
    [ "${lines[16]}" = "**      *****   " ]
    [ "${lines[17]}" = "**** **** ***   " ]
    [ "${lines[18]}" = " ******* ***    " ]
    [ "${lines[19]}" = "         ***    " ]
    [ "${lines[20]}" = "        ***     " ]
    [ "${lines[21]}" = "       ***      " ]
    [ "${lines[22]}" = "      ****      " ]
    [ "${lines[23]}" = "     ***        " ]
    [ "${lines[24]}" = "  ******        " ]
    [ "${lines[25]}" = "  ***           " ]
    [ "${lines[26]}" = "Prediction (output from network for the above input):" ]
    [ "${lines[27]}" = "0:  0.252 %" ]
    [ "${lines[28]}" = "1:  0.253 %" ]
    [ "${lines[29]}" = "2:  0.010 %" ]
    [ "${lines[30]}" = "3:  0.028 %" ]
    [ "${lines[31]}" = "4:  0.005 %" ]
    [ "${lines[32]}" = "5:  4.867 %" ]
    [ "${lines[33]}" = "6:  0.000 %" ]
    [ "${lines[34]}" = "7:  2.864 %" ]
    [ "${lines[35]}" = "8:  7.070 %" ]
    [ "${lines[36]}" = "9: 94.103 % <-- best prediction" ]
}
