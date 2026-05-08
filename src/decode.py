import csv
from json.encoder import INFINITY
import math
import os
import random


_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

_WINDOW_T = 1000  # sliding-window length for acceptance rate plot


def _sliding_acceptance_rate(accepted_flags: list[int], T: int) -> list[float]:
    rate = []
    window_sum = 0
    for t, flag in enumerate(accepted_flags):
        window_sum += flag
        if t >= T:
            window_sum -= accepted_flags[t - T]
        rate.append(window_sum / min(t + 1, T))
    return rate


def plot_diagnostics(log_likelihoods: list[float], accepted_flags: list[int],
                     accuracies: list[float | None]) -> None:
    import matplotlib.pyplot as plt
    iters = range(1, len(log_likelihoods) + 1)
    acceptance_rate = _sliding_acceptance_rate(accepted_flags, _WINDOW_T)

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    fig.suptitle('MCMC Decoding Diagnostics', fontsize=14)

    axes[0].plot(iters, log_likelihoods, linewidth=0.6, color='steelblue')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Log-likelihood')
    axes[0].set_title('(a) Log-likelihood of Accepted State')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, acceptance_rate, linewidth=0.8, color='darkorange')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Acceptance Rate')
    axes[1].set_title(f'(b) Sliding-Window Acceptance Rate  (T = {_WINDOW_T})')
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)

    if accuracies and accuracies[0] is not None:
        axes[2].plot(iters, accuracies, linewidth=0.6, color='forestgreen')
        axes[2].set_ylim(0, 1)
    else:
        axes[2].text(0.5, 0.5, 'No plaintext provided — accuracy unavailable',
                     ha='center', va='center', transform=axes[2].transAxes)
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Accuracy')
    axes[2].set_title('(c) Decoding Accuracy')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mcmc_plots.png', dpi=150)
    plt.show()

def turn_into_idx(cipher: str, alphabet: list[str]):
    cipherList = list(cipher)
    cipherIdx = []
    for i in range(len(cipherList)):
        cipherIdx.append(alphabet.index(cipherList[i]))
    return cipherIdx

def compute_log_likelihood(decoded_idx, letter_probabilities, letter_transition_matrix):
    first_prob = letter_probabilities[decoded_idx[0]]
    if first_prob <= 0:
        return -math.inf

    log_likelihood = math.log(first_prob)

    for k in range(1, len(decoded_idx)):
        prev_char = decoded_idx[k - 1]
        next_char = decoded_idx[k]

        # M[i][j] = P(next = i | previous = j)
        prob = letter_transition_matrix[next_char][prev_char]

        if prob <= 0:
            return -math.inf

        log_likelihood += math.log(prob)

    return log_likelihood

def apply_permutation_to_indices(cipher_idx: list[int], permutation: list[int]) -> list[int]:
    return [permutation[i] for i in cipher_idx]

def _compute_ll_safe(decoded_idx: list[int], letter_probabilities: list[float], letter_transition_matrix: list[list[float]]) -> float:
    if len(decoded_idx) == 0:
        return 0.0
    return compute_log_likelihood(decoded_idx, letter_probabilities, letter_transition_matrix)
def decode1(ciphertext: str, plaintext: str | None = None,
           make_plots: bool = False) -> str:
    import numpy as np

    with open(os.path.join(_DATA_DIR, 'alphabet.csv'), newline='') as f:
        alphabet = next(csv.reader(f))

    with open(os.path.join(_DATA_DIR, 'letter_probabilities.csv'), newline='') as f:
        letter_probabilities = [float(x) for x in next(csv.reader(f))]

    with open(os.path.join(_DATA_DIR, 'letter_transition_matrix.csv'), newline='') as f:
        letter_transition_matrix = [[float(x) for x in row] for row in csv.reader(f)]

    if not ciphertext:
        return ""

    cipher_idx = turn_into_idx(ciphertext, alphabet)
    n = len(cipher_idx)
    words = len(alphabet)

    true_idx = turn_into_idx(plaintext, alphabet) if plaintext is not None else None

    # Bigram counts: bc[next_cipher][prev_cipher]
    bc = np.zeros((words, words), dtype=np.float64)
    symbol_counts = np.zeros(words, dtype=np.int64)

    for x in cipher_idx:
        symbol_counts[x] += 1

    for k in range(1, n):
        bc[cipher_idx[k], cipher_idx[k - 1]] += 1.0

    M_arr = np.array(letter_transition_matrix, dtype=np.float64)
    log_M = np.log(np.maximum(M_arr, 1e-300))

    P_arr = np.array(letter_probabilities, dtype=np.float64)
    log_P = np.log(np.maximum(P_arr, 1e-300))

    first_char = cipher_idx[0]

    def ll_perm(perm):
        # perm[cipher_symbol] = plaintext_symbol
        M_perm = log_M[np.ix_(perm, perm)]
        return float(log_P[perm[first_char]] + np.sum(bc * M_perm))

    def frequency_initial_perm():
        cipher_order = sorted(range(words), key=lambda i: (-symbol_counts[i], i))
        plain_order = sorted(range(words), key=lambda i: (-letter_probabilities[i], i))

        perm = np.zeros(words, dtype=np.int64)
        for c, p in zip(cipher_order, plain_order):
            perm[c] = p
        return perm

    def accept(delta, temperature):
        if delta >= 0:
            return True
        return math.log(random.random()) < delta / temperature

    num_restarts = 6
    iters_per_restart = 50000

    best_ll_global = -math.inf
    best_perm_global = frequency_initial_perm()

    log_likelihoods: list[float] = []
    accepted_flags: list[int] = []
    accuracies: list[float | None] = []

    base_perm = frequency_initial_perm()

    for restart in range(num_restarts):
        rng = random.Random(17 + 101 * restart)

        permutation = base_perm.copy()

        # Small random perturbation so restarts explore different areas.
        for _ in range(restart + 2):
            i, j = rng.sample(range(words), 2)
            permutation[i], permutation[j] = permutation[j], permutation[i]

        current_ll = ll_perm(permutation)
        best_ll = current_ll
        best_perm = permutation.copy()

        for step in range(iters_per_restart):
            i, j = rng.sample(range(words), 2)

            new_perm = permutation.copy()
            new_perm[i], new_perm[j] = new_perm[j], new_perm[i]

            proposed_ll = ll_perm(new_perm)
            delta = proposed_ll - current_ll

            # Anneal: more random early, stricter later.
            if step < iters_per_restart // 3:
                temperature = 3.0 - 2.0 * step / max(1, iters_per_restart // 3)
            else:
                temperature = 1.0

            was_accepted = accept(delta, temperature)

            if was_accepted:
                permutation = new_perm
                current_ll = proposed_ll

                if current_ll > best_ll:
                    best_ll = current_ll
                    best_perm = permutation.copy()

            if make_plots and restart == 0:
                log_likelihoods.append(current_ll)
                accepted_flags.append(1 if was_accepted else 0)
                if true_idx is not None:
                    decoded = [int(permutation[c]) for c in cipher_idx]
                    correct = sum(a == b for a, b in zip(decoded, true_idx))
                    accuracies.append(correct / n)
                else:
                    accuracies.append(None)

        if best_ll > best_ll_global:
            best_ll_global = best_ll
            best_perm_global = best_perm.copy()

    if make_plots:
        plot_diagnostics(log_likelihoods, accepted_flags, accuracies)

    plaintext_idx = [int(best_perm_global[c]) for c in cipher_idx]
    return ''.join(alphabet[i] for i in plaintext_idx)


def decode(ciphertext: str, breakpoint: bool, plaintext: str | None = None,
           make_plots: bool = False) -> str:
    if(not breakpoint):
        return decode1(ciphertext, plaintext, make_plots)
    else:
        with open(os.path.join(_DATA_DIR, 'alphabet.csv'), newline='') as f:
            alphabet = next(csv.reader(f))

        with open(os.path.join(_DATA_DIR, 'letter_probabilities.csv'), newline='') as f:
            letter_probabilities = [float(x) for x in next(csv.reader(f))]

        with open(os.path.join(_DATA_DIR, 'letter_transition_matrix.csv'), newline='') as f:
            letter_transition_matrix = [[float(x) for x in row] for row in csv.reader(f)]

        breakp = find_breakpoint_fast(ciphertext, alphabet)
        return decode1(ciphertext[:breakp]) + decode1(ciphertext[breakp:])


def find_breakpoint_fast(ciphertext, alphabet, window=200, step=10):
    char_to_idx = {c: i for i, c in enumerate(alphabet)}
    idx = [char_to_idx[c] for c in ciphertext]
    words = len(alphabet)

    best_score = -1
    best_j = len(idx) // 2

    for j in range(window, len(idx) - window, step):
        left = idx[j-window:j]
        right = idx[j:j+window]

        c1 = [0] * words
        c2 = [0] * words

        for x in left:
            c1[x] += 1
        for x in right:
            c2[x] += 1

        p1 = [x / window for x in c1]
        p2 = [x / window for x in c2]

        score = sum(abs(a - b) for a, b in zip(p1, p2))

        if score > best_score:
            best_score = score
            best_j = j

    return best_j