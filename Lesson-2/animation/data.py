# All values computed from running Lesson-2/exercises.py with seed 2147483647
# DO NOT EDIT MANUALLY — these are real model outputs

NUM_NAMES = 32032
NUM_TRIGRAM_EXAMPLES = 228146

# stoi mapping (full)
STOI = {
    ".": 0,
    "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8,
    "i": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14, "o": 15,
    "p": 16, "q": 17, "r": 18, "s": 19, "t": 20, "u": 21, "v": 22,
    "w": 23, "x": 24, "y": 25, "z": 26,
}
ITOS = {v: k for k, v in STOI.items()}

# Loss values at key training iterations
LOSS_CURVE = {
    0: 4.242241,
    1: 3.512132,
    2: 3.326476,
    5: 2.844943,
    10: 2.633170,
    20: 2.510233,
    50: 2.431067,
    100: 2.394003,
    199: 2.442222,
}

# Trained probability distributions: P(next | c1, c2) — top 10
# Each entry: list of (char, probability) tuples
TRAINED_PROBS = {
    (".", "."): [
        ("a", 0.2228), ("k", 0.0790), ("m", 0.0696), ("j", 0.0694),
        ("s", 0.0593), ("d", 0.0500), ("c", 0.0462), ("r", 0.0455),
        ("l", 0.0449), ("b", 0.0393),
    ],
    (".", "e"): [
        ("l", 0.2341), ("a", 0.1532), ("r", 0.1495), ("n", 0.0682),
        ("m", 0.0674), ("v", 0.0481), ("y", 0.0403), ("s", 0.0379),
        ("e", 0.0351), ("d", 0.0323),
    ],
    ("e", "m"): [
        ("a", 0.3026), (".", 0.2280), ("i", 0.1490), ("e", 0.0736),
        ("m", 0.0463), ("o", 0.0438), ("y", 0.0377), ("b", 0.0183),
        ("r", 0.0169), ("c", 0.0104),
    ],
    ("m", "m"): [
        ("a", 0.3300), ("i", 0.2555), ("e", 0.1930), ("y", 0.0673),
        ("r", 0.0323), ("o", 0.0281), (".", 0.0246), ("c", 0.0135),
        ("u", 0.0114), ("k", 0.0074),
    ],
    ("m", "a"): [
        ("r", 0.2394), ("n", 0.1391), ("l", 0.1049), (".", 0.0901),
        ("y", 0.0622), ("h", 0.0506), ("i", 0.0497), ("k", 0.0451),
        ("d", 0.0399), ("t", 0.0307),
    ],
}

# Random-init distribution for (., .) — for comparison
RANDOM_INIT_PROBS = {
    (".", "."): [
        ("o", 0.3053), ("z", 0.1608), ("n", 0.1489), (".", 0.0820),
        ("y", 0.0734), ("k", 0.0332), ("g", 0.0316), ("a", 0.0239),
        ("p", 0.0207), ("t", 0.0194),
    ],
}

# Loss example: P(e | ., .)
RANDOM_P_E_GIVEN_START = 0.002566
RANDOM_LOSS_E = 5.9653
TRAINED_P_E_GIVEN_START = 0.026982
TRAINED_LOSS_E = 3.6126

# Sampled names from trained model (seed=42)
SAMPLED_NAMES = [
    "anugeenvi", "smarbian", "dante", "na", "silayley",
    "kamah", "auman", "ea", "achaden", "dazi",
]

# Example names from dataset (first 10)
DATASET_NAMES = [
    "emma", "olivia", "ava", "isabella", "sophia",
    "charlotte", "mia", "amelia", "harper", "evelyn",
]

# Emma trigram breakdown: . . e m m a .
EMMA_CHARS = [".", ".", "e", "m", "m", "a", "."]
EMMA_INDICES = [0, 0, 5, 13, 13, 1, 0]
EMMA_TRIGRAMS = [
    ((".", "."), "e"),
    ((".", "e"), "m"),
    (("e", "m"), "m"),
    (("m", "m"), "a"),
    (("m", "a"), "."),
]
