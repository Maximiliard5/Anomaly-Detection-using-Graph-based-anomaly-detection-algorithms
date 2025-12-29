import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

#Ex1
#1.1
def load_weighted_graph_txt(fname="ca-AstroPh.txt", max_rows=1500):
    G = nx.Graph()

    with open(fname, "r", encoding="utf-8") as f:
        for i,line in enumerate(f):
            if i>=max_rows:
                break

            line=line.strip()

            u,v=line.split()[:2]

            if G.has_edge(u,v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u,v,weight=1)

    return G


G=load_weighted_graph_txt()
print("|V| =", G.number_of_nodes(), "|E| =", G.number_of_edges())

plt.figure(figsize=(10, 10))
nx.draw(G, node_size=20, alpha=0.7)
plt.show()

#1.2
def principal_eigenvalue_weighted_adj(H):
    n=H.number_of_nodes()

    nodes=list(H.nodes())
    A=nx.to_numpy_array(H, nodelist=nodes, weight="weight", dtype=float)
    evals,_=np.linalg.eigh(A)

    return float(evals[-1])

def add_egonet_features(G):
    Ni,Ei,Wi,lam={},{},{},{}

    for node in G.nodes():
        ego=nx.ego_graph(G, node, radius=1, center=True)

        #Nr of neighbors
        Ni[node]=G.degree(node)
        #Edges inside egonet
        Ei[node]=ego.number_of_edges()
        #Weights of egonet i
        Wi[node]=ego.size(weight="weight")
        #Principal Eigenvalue
        lam[node]=principal_eigenvalue_weighted_adj(ego)

    nx.set_node_attributes(G,Ni, "Ni")
    nx.set_node_attributes(G,Ei, "Ei")
    nx.set_node_attributes(G,Wi, "Wi")
    nx.set_node_attributes(G,lam, "lambda_w")

add_egonet_features(G)
print("Example node attrs:", next(iter(G.nodes(data=True))))

#1.3
def fit_powerlaw_and_score(G: nx.Graph):
    nodes=list(G.nodes())
    Ni=np.array([G.nodes[n]["Ni"] for n in nodes], dtype=float)
    Ei=np.array([G.nodes[n]["Ei"] for n in nodes], dtype=float)

    #Keep only the nodes/edges with values >0
    mask=(Ni > 0) & (Ei > 0)
    X=np.log(Ni[mask]).reshape(-1, 1)
    y=np.log(Ei[mask])

    lr=LinearRegression()
    lr.fit(X,y)

    a=float(lr.intercept_)
    theta=float(lr.coef_[0])
    C=math.exp(a)

    scores={}
    for n in nodes:
        x_i=float(G.nodes[n]["Ni"])
        y_i=float(G.nodes[n]["Ei"])

        y_hat=C*(x_i**theta)
        mx=max(y_i, y_hat)
        mn=min(y_i,y_hat) if min(y_i, y_hat)>0 else 1e-12
        scores[n]=(mx/mn)*math.log(abs(y_i - y_hat)+1.0)

    nx.set_node_attributes(G,scores, "score_reg")
    return scores, (C,theta)

scores_reg, (C,theta) = fit_powerlaw_and_score(G)
print("Power-law: Ei = C * Ni^theta with C=", C, "theta=", theta)

#Ex1.4
def draw_topk(G, scores, top_k=10, title=""):
    top_nodes=[n for n, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]]

    nodelist=list(G.nodes())
    node_color=["red" if n in top_nodes else "lightgray" for n in nodelist]

    pos=nx.spring_layout(G, seed=42)
    plt.figure(figsize=(10, 8))
    nx.draw(
        G, pos,
        nodelist=nodelist,
        node_color=node_color,
        node_size=30,
        width=0.5,
        edge_color="gray",
        with_labels=False
    )
    plt.title(title)
    plt.show()

    return top_nodes

top10_reg = draw_topk(
    G, scores_reg, top_k=10,
    title="Ex1: Top-10 anomalies by regresion score (Ei vs Ni)",
)
print("Top-10 (regression):", top10_reg)

#Ex1.5

def normalize(arr):
    mn,mx=float(arr.min()), float(arr.max())
    if mx - mn < 1e-12:
        return np.zeros_like(arr)
    return (arr-mn)/(mx-mn)

def combined_reg_lof_scores(G, reg_scores):
    nodes=list(G.nodes())
    Ni=np.array([G.nodes[n]["Ni"] for n in nodes], dtype=float)
    Ei=np.array([G.nodes[n]["Ei"] for n in nodes], dtype=float)

    X=np.vstack([np.log(Ni+1.0), np.log(Ei+1.0)]).T
    X=StandardScaler().fit_transform(X)

    n_neighbors=min(20,max(2,len(nodes)-1))
    lof=LocalOutlierFactor(n_neighbors=n_neighbors)
    lof.fit_predict(X)


    lof_score=-lof.negative_outlier_factor_

    reg_arr=np.array([reg_scores[n] for n in nodes], dtype=float)
    combined=normalize(reg_arr)+normalize(lof_score)

    combined_scores={n: float(s) for n, s in zip(nodes, combined)}
    nx.set_node_attributes(G,combined_scores, "score_combined")
    return combined_scores

scores_combined = combined_reg_lof_scores(G, scores_reg)

top10_combined = draw_topk(
    G, scores_combined, top_k=10,
    title="Ex1: Top-10 anomalies by (normalized regression + LOF)",
)
print("Top-10 (combined):", top10_combined)

#Ex2
#2.1
def connect_components_with_random_edges(G):
    while not nx.is_connected(G):
        comps = [list(c) for c in nx.connected_components(G)]
        c0, c1 = comps[0], comps[1]
        u = random.choice(c0)
        v = random.choice(c1)
        if not G.has_edge(u, v):
            G.add_edge(u, v, weight=1)

def set_all_edge_weights(G, w=1):
    for u, v in G.edges():
        G[u][v]["weight"] = w

def draw_topk_no_seed(G, scores, top_k=10, title=""):
    top_nodes = [n for n, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]]

    nodelist = list(G.nodes())
    node_color = ["red" if n in top_nodes else "lightgray" for n in nodelist]

    pos = nx.spring_layout(G)  # no seed
    plt.figure(figsize=(10, 8))
    nx.draw(
        G, pos,
        nodelist=nodelist,
        node_color=node_color,
        node_size=30,
        width=0.5,
        edge_color="gray",
        with_labels=False
    )
    plt.title(title)
    plt.show()

    return top_nodes

def fit_powerlaw_and_score_features(G, x_key, y_key):
    nodes = list(G.nodes())
    x = np.array([G.nodes[n][x_key] for n in nodes], dtype=float)
    y = np.array([G.nodes[n][y_key] for n in nodes], dtype=float)

    mask = (x > 0) & (y > 0)
    X = np.log(x[mask]).reshape(-1, 1)
    Y = np.log(y[mask])

    lr = LinearRegression()
    lr.fit(X, Y)

    a = float(lr.intercept_)
    theta = float(lr.coef_[0])
    C = math.exp(a)

    scores = {}
    for n in nodes:
        xi = float(G.nodes[n][x_key])
        yi = float(G.nodes[n][y_key])

        yhat = C * (xi ** theta) if xi > 0 else 0.0
        mx = max(yi, yhat)
        mn = min(yi, yhat)
        if mn <= 0:
            mn = 1e-12

        scores[n] = (mx / mn) * math.log(abs(yi - yhat) + 1.0)

    return scores, (C, theta)

def ex2_1_clique_detection():
    #Regular graph: 100 nodes, degree 3
    G_reg = nx.random_regular_graph(d=3, n=100)
    #Caveman: 10 cliques of size 20 (connected)
    G_cave = nx.connected_caveman_graph(l=10, k=20)

    #Merge with prefixes
    G = nx.union(G_reg, G_cave, rename=("R_", "C_"))

    #Ensure weights exist and merged graph is connected
    set_all_edge_weights(G, 1)
    connect_components_with_random_edges(G)

    #Add a few extra random edges between the two parts
    nodes_R = [n for n in G.nodes() if str(n).startswith("R_")]
    nodes_C = [n for n in G.nodes() if str(n).startswith("C_")]
    for _ in range(10):
        u = random.choice(nodes_R)
        v = random.choice(nodes_C)
        if not G.has_edge(u, v):
            G.add_edge(u, v, weight=1)

    plt.figure(figsize=(10, 10))
    nx.draw(G, node_size=15, alpha=0.7, with_labels=False)
    plt.title("Ex2.1: merged (regular + caveman) graph")
    plt.show()

    #Compute egonet features
    add_egonet_features(G)

    #Score using Ei vs Ni
    scores, (C, theta) = fit_powerlaw_and_score_features(G, x_key="Ni", y_key="Ei")
    print("Ex2.1 power-law: Ei = C * Ni^theta with C=", C, "theta=", theta)

    top10 = draw_topk_no_seed(G, scores, top_k=10,
                             title="Ex2.1: Top-10 clique-likely nodes (Ei vs Ni)")
    print("Ex2.1 Top-10:", top10)
    return G, top10

G_ex2_1, top10_ex2_1 = ex2_1_clique_detection()


#2.2

def boost_egonet_edge_weights(G, center_node, delta=10):
    ego = nx.ego_graph(G, center_node, radius=1, center=True)
    for u, v in ego.edges():
        if "weight" not in G[u][v]:
            G[u][v]["weight"] = 1
        G[u][v]["weight"] += delta

def ex2_2_heavy_vicinity():
    #Two regular graphs: 100 nodes degree 3, and 100 nodes degree 5
    G1 = nx.random_regular_graph(d=3, n=100)
    G2 = nx.random_regular_graph(d=5, n=100)

    G = nx.union(G1, G2, rename=("A_", "B_"))

    #Make connected + initialize all weights to 1
    set_all_edge_weights(G, 1)
    connect_components_with_random_edges(G)

    #Pick 2 random nodes and boost all edge weights in their egonets by +10
    nodes = list(G.nodes())
    injected_centers = random.sample(nodes, 2)
    for c in injected_centers:
        boost_egonet_edge_weights(G, c, delta=10)

    print("Ex2.2 injected heavy-vicinity centers:", injected_centers)

    #Recompute egonet features (Wi depends on weights)
    add_egonet_features(G)

    #Score using Wi vs Ei
    scores, (C, theta) = fit_powerlaw_and_score_features(G, x_key="Ei", y_key="Wi")
    print("Ex2.2 power-law: Wi = C * Ei^theta with C=", C, "theta=", theta)

    top4 = draw_topk_no_seed(G, scores, top_k=4,
                             title="Ex2.2: Top-4 heavy-vicinity nodes (Wi vs Ei)")
    print("Ex2.2 Top-4:", top4)
    return G, injected_centers, top4

G_ex2_2, injected_centers, top4_ex2_2 = ex2_2_heavy_vicinity()