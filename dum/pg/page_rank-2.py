import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

def read_nodes(file_path):
    with open(file_path, "r") as f:
        nodes = [line.strip() for line in f if line.strip()]
    return nodes

def read_edges(file_path):
    edges = []
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                edges.append((parts[0], parts[1]))
    return edges

def build_graph(nodes, edges):
    n = len(nodes)
    node_index = {node: i for i, node in enumerate(nodes)}

    # adjacency dict
    adj_dict = {node: [] for node in nodes}
    for u, v in edges:
        adj_dict[u].append(v)

    # adjacency matrix
    adj_matrix = np.zeros((n, n))
    for u, v in edges:
        i, j = node_index[u], node_index[v]
        adj_matrix[i, j] = 1

    return adj_dict, adj_matrix, node_index

def pagerank(adj_matrix, alpha=0.15, tol=1e-6, max_iter=100):
    n = adj_matrix.shape[0]

    # Step 1: Build H (row normalized)
    H = np.zeros_like(adj_matrix, dtype=float)
    for i in range(n):
        row_sum = np.sum(adj_matrix[i])
        if row_sum == 0:
            H[i, :] = 1.0 / n
        else:
            H[i, :] = adj_matrix[i] / row_sum

    # Step 2: Build P
    P = (1 - alpha) * H + (alpha / n) * np.ones((n, n))

    # Step 3: Initialize PR(0)
    pr = np.ones(n) / n

    # Step 4: Power iteration
    for iteration in range(max_iter):
        new_pr = pr @ P
        diff = np.linalg.norm(new_pr - pr, 1)
        print(f"Iteration {iteration+1}, diff={diff:.6f}")
        if diff < tol:
            break
        pr = new_pr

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

# ---------------- Example Usage ----------------
if __name__ == "__main__":
    # Example input files:
    nodes = read_nodes("nodes.txt")
    edges = read_edges("edges.txt")

    adj_dict, adj_matrix, node_index = build_graph(nodes, edges)

    print("Adjacency Dictionary:")
    for k, v in adj_dict.items():
        print(k, "->", v)

    print("\nAdjacency Matrix:\n", adj_matrix)

    pr_values = pagerank(adj_matrix, alpha=0.15, tol=1e-6)
    print("\nFinal PageRank values:")
    for node, score in zip(nodes, pr_values):
        print(f"{node}: {score:.4f}")

    # Plot graph
    plot_graph(nodes, edges, pr_values)
