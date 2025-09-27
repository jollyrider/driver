import pandas as pd
import numpy as np
from numpy.linalg import svd, norm
import math

# ---------- Term-Document Matrix ----------
def create_tdm(sentences):
    all_words = []
    for sent in sentences:
        words = sent.lower().split()
        all_words.extend(words)

    terms = sorted(list(set(all_words)))
    num_terms = len(terms)
    num_docs = len(sentences)

    tdm = pd.DataFrame(0, index=terms, columns=range(num_docs))

    for j, sent in enumerate(sentences):
        words = sent.lower().split()
        for word in words:
            tdm.loc[word, j] += 1

    tdm_matrix = tdm.to_numpy()
    return tdm_matrix, terms

# ---------- TF-IDF ----------
def compute_tfidf(tdm_matrix):
    num_terms, num_docs = tdm_matrix.shape
    tfidf = np.zeros((num_terms, num_docs))
    df = np.sum(tdm_matrix > 0, axis=1)

    for i in range(num_terms):
        idf = math.log10((num_docs+1) / (1 + df[i]))  # smooth IDF
        for j in range(num_docs):
            tf = tdm_matrix[i, j] / max(1, np.sum(tdm_matrix[:, j]))
            tfidf[i, j] = tf * idf

    return tfidf

# ---------- Document Ranking (LSI) ----------
def rank_documents(query, terms, U, Sigma, Vh, sentences):
    # Query vector
    query_vec = np.array([query.lower().split().count(term) for term in terms])

    # Project query into LSI space (scale by Sigma)
    query_lsa = (query_vec @ U) @ Sigma  # shape: (k,)

    # Document vectors in LSI space
    doc_vectors = (Sigma @ Vh).T  # shape: (num_docs, k)

    # Cosine similarity
    query_norm = norm(query_lsa)
    doc_norms = norm(doc_vectors, axis=1)
    similarities = np.dot(doc_vectors, query_lsa) / (doc_norms * query_norm + 1e-10)

    # Rank documents
    ranked_idx = np.argsort(similarities)[::-1]
    return [(sentences[i], similarities[i]) for i in ranked_idx]


# ---------- Main ----------
if __name__ == "__main__":
    sentences = [
        "Data science is fun",
        "machine learning is part of data science",
        "Deep learning is a subset of machine learning"
    ]

    # ---------- Build TF-IDF ----------
    tf_matrix, terms = create_tdm(sentences)
    tfidf_matrix = compute_tfidf(tf_matrix)

    print("TF-IDF Matrix:")
    print(pd.DataFrame(np.round(tfidf_matrix, 3), index=terms))

    # ---------- SVD ----------
    U, Sigma_full, Vh_full = svd(tfidf_matrix)

    # ---------- Truncate for LSI ----------
    k = 2  # number of latent concepts
    U_k = U[:, :k]
    Sigma_k = np.diag(Sigma_full[:k])
    Vh_k = Vh_full[:k, :]

    # ---------- Query Ranking ----------
    query = "machine"
    ranked_docs = rank_documents(query, terms, U_k, Sigma_k, Vh_k, sentences)

    print(f"\nRanking of documents for query: '{query}'\n")
    for doc, score in ranked_docs:
        print(f"Score: {score:.4f} => {doc}")