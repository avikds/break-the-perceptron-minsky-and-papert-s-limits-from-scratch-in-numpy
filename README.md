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

---

Built on Deep-ML.
