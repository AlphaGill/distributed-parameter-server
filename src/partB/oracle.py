# B3 oracle: the math for predicting where the weights should end up 
import math
import random


# make the hidden target w*
def make_target(num_keys, width):
    rng = random.Random(0)
    target = []
    for _ in range(num_keys):
        row = [rng.uniform(-1.0, 1.0) for _ in range(width)]
        target.append(row)
    return target


# the gradient a worker pushes: how far each weight is from the target (g = w - w*)
def gradient(weights, target):
    grads = []
    for w_row, t_row in zip(weights, target):
        grads.append([w - t for w, t in zip(w_row, t_row)])
    return grads


# euclidean distance between two lists of vectors
def distance(weights, target):
    total = 0
    for w_row, t_row in zip(weights, target):
        for w, t in zip(w_row, t_row):
            total += (w - t) ** 2
    return math.sqrt(total)


# the formula: predicted distance after t rounds, with m workers and learning rate lr
def expected_distance(start_distance, lr, m, t):
    return abs(1 - lr * m) ** t * start_distance
