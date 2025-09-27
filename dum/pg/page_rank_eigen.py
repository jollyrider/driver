import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

def read_nodes(file_path):
    with open(file_path, 'r') as f:
        nodes = [line.strip() for line in f if line.strip()]
    return nodes

def read_edges(file_path):
    edges = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                edges.append((parts[0], parts[1]))
    return edges

def build_graph(nodes, edges):
    n = len(nodes)
    node_index = {node: i for i, node in enumerate(nodes)}

    # adjacency matrix
    adj_matrix = np.zeros((n, n))
    for u, v in edges:
        adj_matrix[node_index[u], node_index[v]] = 1

    # adjacency dict
    adj_dict = {node: [] for node in nodes}
    for u, v in edges:
        adj_dict[u].append(v)

    return adj_matrix, adj_dict, node_index

def pagerank_eigen(adj_matrix, alpha=0.15):
    n = adj_matrix.shape[0]

    # Step 1: Handle dangling nodes
    H = adj_matrix.copy().astype(float)
    for i in range(n):
        if np.sum(H[i]) == 0:
            H[i] = 1.0 / n
        else:
            H[i] /= np.sum(H[i])

    # Step 2: Transition matrix P
    P = (1 - alpha) * H + (alpha / n) * np.ones((n, n))

    # Step 3: Eigen decomposition of P^T
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1))   # eigenvalue ~ 1
    pr = np.real(eigvecs[:, idx])

    # Normalize so sum = 1
    pr = pr / np.sum(pr)
    return pr

def plot_graph(nodes, edges, pr_values):
    # Build graph
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    # Scale PageRank values for node size
    sizes = 3000 * pr_values  

    # Circular layout for consistent placement
    pos = nx.circular_layout(G)

    plt.figure(figsize=(6,6))
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color="skyblue", edgecolors="black")
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold")
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=15, edge_color="gray", alpha=0.6)

    plt.title("Graph with PageRank Node Sizes")
    plt.axis("off")
    plt.show()


nodes = read_nodes("nodes.txt")
edges = read_edges("edges.txt")

adj_matrix, adj_dict, node_index = build_graph(nodes, edges)

print("Adjacency Matrix:\n", adj_matrix)
print("Adjacency Dict:\n", adj_dict)

pr = pagerank_eigen(adj_matrix, alpha=0.15)
print("\nPageRank Scores (Eigen method):")
for node, score in zip(nodes, pr):
    print(f"{node}: {score:.4f}")

print(f"Sum of PR values = {np.sum(pr):.4f}")

# Plot graph with PR values
plot_graph(nodes, edges, pr)
