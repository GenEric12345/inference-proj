import csv
from json.encoder import INFINITY
import math
import os
import random

import matplotlib.pyplot as plt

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

    with open(os.path.join(_DATA_DIR, 'alphabet.csv'), newline='') as f:
        alphabet = next(csv.reader(f))

    with open(os.path.join(_DATA_DIR, 'letter_probabilities.csv'), newline='') as f:
        letter_probabilities = [float(x) for x in next(csv.reader(f))]

    with open(os.path.join(_DATA_DIR, 'letter_transition_matrix.csv'), newline='') as f:
        letter_transition_matrix = [[float(x) for x in row] for row in csv.reader(f)]

    cipher_idx = turn_into_idx(ciphertext, alphabet)
    n = len(cipher_idx)
    words = len(alphabet)

    true_idx = turn_into_idx(plaintext, alphabet) if plaintext is not None else None

    def ll(decoded_idx):
        return _compute_ll_safe(decoded_idx, letter_probabilities, letter_transition_matrix)

    def accept(new_ll, cur_ll):
        log_a = new_ll - cur_ll
        return log_a >= 0 or math.log(random.random()) < log_a

    permutation = list(range(words))
    current_decoded = apply_permutation_to_indices(cipher_idx, permutation)
    current_ll = ll(current_decoded)

    log_likelihoods: list[float] = []
    accepted_flags: list[int] = []
    accuracies: list[float | None] = []
    best_ll = current_ll
    best_perm = permutation
    for _ in range(10000):
        i, j = random.sample(range(words), 2)
        new_perm = permutation.copy()
        new_perm[i], new_perm[j] = new_perm[j], new_perm[i]
        proposed_decoded = apply_permutation_to_indices(cipher_idx, new_perm)
        proposed_ll = ll(proposed_decoded)

        was_accepted = accept(proposed_ll, current_ll)
        if was_accepted:
            permutation = new_perm
            current_decoded = proposed_decoded
            current_ll = proposed_ll
            if(best_ll < proposed_ll):
                best_perm = permutation
                best_ll = proposed_ll

        if make_plots:
            log_likelihoods.append(current_ll)
            accepted_flags.append(1 if was_accepted else 0)
            if true_idx is not None:
                correct = sum(a == b for a, b in zip(current_decoded, true_idx))
                accuracies.append(correct / n)
            else:
                accuracies.append(None)

    if make_plots:
        plot_diagnostics(log_likelihoods, accepted_flags, accuracies)

    plaintext_idx = apply_permutation_to_indices(cipher_idx, best_perm)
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

        cipher_idx = turn_into_idx(ciphertext, alphabet)
        n = len(cipher_idx)
        words = len(alphabet)

        true_idx = turn_into_idx(plaintext, alphabet) if plaintext is not None else None


        cipherText1=''
        cipherText2=''
        bestKL = -INFINITY
        breakp = 0
        decoded = ''
        print('one')
        for j in range(1,len(cipher_idx)-1):

            cipherText1 = decode1(''.join(alphabet[i] for i in cipher_idx[:j]), None, False)
            cipherText2 = decode1(''.join(alphabet[i] for i in cipher_idx[j:]), None, False)

            cipher_idx1 = turn_into_idx(cipherText1, alphabet)
            cipher_idx2 = turn_into_idx(cipherText2, alphabet)

            distr1 = [0]*words
            distr2 = [0]*words

            for letter in cipher_idx1:
                distr1[letter] = distr1[letter] +1
            for letter in cipher_idx2:
                distr2[letter] = distr2[letter] +1

            total1 = sum(distr1)
            probs1 = [a/total1 for a in distr1]
            total2 = sum(distr2)
            probs2 = [a/total2 for a in distr2]

            KL1 = 0
            KL2 = 0
            for i in range(len(probs1)):
                if probs1[i] > 0 and letter_probabilities[i] > 0:
                    KL1 = KL1 + probs1[i] * (math.log(probs1[i]) - math.log(letter_probabilities[i]))

            for i in range(len(probs2)):
                if probs2[i] > 0 and letter_probabilities[i] > 0:
                    KL2 = KL2 + probs2[i] * (math.log(probs2[i]) - math.log(letter_probabilities[i]))

            avg_KL = (KL1+KL2)/2
            if avg_KL>bestKL:
                bestKL = avg_KL
                breakp = j
                decoded = cipherText1 + cipherText2
        return decoded
