# Break the Perceptron: Minsky and Papert's Limits from Scratch in NumPy

Perceptrons: An Introduction to Computational Geometry (Minsky and Papert, 1969), worked through in NumPy. The book defines a perceptron as one threshold unit that adds up weighted votes from simple predicates, each of which looks at only a few points of a retina, and then proves what such a machine can and cannot compute. You build that machine from masks, train it with the perceptron learning rule, and check that the number of mistakes stays under the bound of the convergence theorem on predicates it can represent. Then you break it three times, and each time you prove the failure instead of watching training stall: a linear program shows that no weights exist for XOR, the order of parity equals the size of the retina and its weights double with every point a mask sees, and four figures show that a perceptron whose predicates see only part of the retina cannot decide whether a figure is connected. You finish by repairing every failure with one hidden layer of threshold units set by hand and an output unit trained by the same learning rule.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** all_masks
- [x] **2.** mask_features
- [x] **3.** train_perceptron
- [x] **4.** mistake_bound
- [x] **5.** is_separable
- [x] **6.** predicate_order
- [x] **7.** parity_weights
- [x] **8.** is_connected
- [x] **9.** window_features
- [x] **10.** threshold_layer
- [x] **11.** parity_hidden_layer
- [x] **12.** train_two_layer

## Results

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
