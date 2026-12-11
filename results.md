# Results

```
[1] five points, masks of size <= 1: mistakes of the learning rule / bound of the convergence theorem
    at least 3 on  converged, 42 mistakes, bound 270, order 1
    at least 1 on  converged, 10 mistakes, bound 126, order 1
    all 5 on       converged, 45 mistakes, bound 606, order 1

[2] XOR, masks of size <= 1: weights exist: False; learning rule: cycle after 9 mistakes
    14 of the 16 predicates of two points have weights
    with the mask (0, 1): weights exist: True; converged after 16 mistakes, weights [0, 1, 1, -3]

[3] parity on R points with masks: order, largest weight, mistakes of the learning rule with all 2^R masks
    R = 2: order 2, largest weight  4,   16 mistakes (bound 100); odd and even totals equal on smaller masks: True
    R = 3: order 3, largest weight  8,  114 mistakes (bound 1000); odd and even totals equal on smaller masks: True
    R = 4: order 4, largest weight 16,  816 mistakes (bound 10000); odd and even totals equal on smaller masks: True
    R = 5: order 5, largest weight 32, 5976 mistakes (bound 100000); odd and even totals equal on smaller masks: True

[4] four figures on a 5 x 7 retina
    #######   #######   #######   #######
    #.....#   #......   ......#   .......
    #######   #######   #######   #######
    .......   ......#   #......   #.....#
    #######   #######   #######   #######
    connected: False, True, True, False
    window width : weights exist (* = figures 1 + 4 and 2 + 3 have equal feature totals)
    1:no*  2:no*  3:no*  4:no*  5:no*  6:no*  7:yes
    3 x 3 windows: 21 features, learning rule: cycle

[5] one hidden layer of threshold units, output unit trained by the same rule
    XOR with OR and AND units: converged after 6 mistakes, output weights [0, 1, -2]
    parity, R = 2: 2 hidden units, converged after 6 mistakes, largest weight 2 (masks: 4 of them, largest weight 4)
    parity, R = 5: 5 hidden units, converged after 24 mistakes, largest weight 3 (masks: 32 of them, largest weight 32)
    parity, R = 8: 8 hidden units, converged after 62 mistakes, largest weight 6 (masks: 256 of them, largest weight 256)
    the four figures, two units that each read one cell from both ends: converged after 4 mistakes
```
