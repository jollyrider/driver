import numpy as np
import random

def get_ngrams(sequence, n):
    words = sequence.split()
    return [' '.join(words[i:i+n]) for i in range(len(words) - n + 1)]

def create_shingle_doc_matrix(sequences, n):
    all_shingles = sorted({sh for seq in sequences for sh in get_ngrams(seq, n)})
    matrix = np.zeros((len(all_shingles), len(sequences)), dtype=int)
    for j, doc in enumerate(sequences):
        doc_shingles = get_ngrams(doc, n)
        for i, sh in enumerate(all_shingles):
            if sh in doc_shingles:
                matrix[i, j] = 1
    return matrix, all_shingles

def compute_signature_matrix_random(shingle_doc_matrix, num_permutations):
    n_shingles, n_docs = shingle_doc_matrix.shape
    sig_matrix = np.full((num_permutations, n_docs), np.inf)

    for p in range(num_permutations):
        perm = list(range(n_shingles))
        random.shuffle(perm)   # random order of shingles
        print("Permutation:", perm)

        # For each document, pick the first shingle that appears in this permutation
        for doc in range(n_docs):
            for rank, row in enumerate(perm, start=1):   # rank starts at 1, not 0
                if shingle_doc_matrix[row, doc] == 1:
                    sig_matrix[p, doc] = rank   # store the rank instead of shingle index
                    break
    return sig_matrix


def minhash_similarity(sig_vec1, sig_vec2):
    #print(np.sum(sig_vec1 == sig_vec2))
    return np.sum(sig_vec1 == sig_vec2) / len(sig_vec1)

def print_pairwise_similarity_matrix(sig_matrix):
    n_docs = sig_matrix.shape[1]
    print("Pairwise Similarity Matrix:")
    for i in range(n_docs):
        for j in range(n_docs):
            if i == j:
                print("*", end="\t")
            elif i < j:
                sim = minhash_similarity(sig_matrix[:, i], sig_matrix[:, j])
                print(f"{sim:.3f}", end="\t")
            else:
                print("-", end="\t")
        print()

def detect_duplicates(sig_matrix, threshold=0.9):
    n_docs = sig_matrix.shape[1]
    print(f"\nDuplicates (similarity >= {threshold}):")
    found = False
    for i in range(n_docs):
        for j in range(i+1, n_docs):
            sim = minhash_similarity(sig_matrix[:, i], sig_matrix[:, j])
            if sim >= threshold:
                print(f"Docs {i+1} & {j+1}: {sim:.2f}")
                found = True
    if not found:
        print("No duplicates found.")

# Example usage
sequences = ["the cat sat", "the dog ran", "cat and dog", "the cat ran"]
n = 2
shingle_doc_matrix, shingles = create_shingle_doc_matrix(sequences, n)
print("Shingles:", shingles)
print("Shingle-Doc Matrix:\n", shingle_doc_matrix)

num_permutations = 3
sig_matrix = compute_signature_matrix_random(shingle_doc_matrix, num_permutations)
print("Signature Matrix:\n", sig_matrix)

print_pairwise_similarity_matrix(sig_matrix)
detect_duplicates(sig_matrix, threshold=0.9)
