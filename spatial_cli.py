import json
import argparse
import numpy as np
import networkx as nx

def load_semantic(path="semantization.json"):
    with open(path, "r") as f:
        data = json.load(f)
    # Centroids: lista de dicts {"label": int, "point": [x,y,z]}
    return data["centroids"]

def build_graph(centroids):
    G = nx.Graph()
    # Nodo origin
    G.add_node("origin", coord=np.array([0.0, 0.0, 0.0]))
    # Añadimos nodos de objetos
    for c in centroids:
        lbl = c["label"]
        pt = np.array(c["point"])
        G.add_node(lbl, coord=pt)
    # Añadimos aristas completas con pesos=distancia euclídea
    nodes = list(G.nodes)
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            u, v = nodes[i], nodes[j]
            pu, pv = G.nodes[u]["coord"], G.nodes[v]["coord"]
            dist = np.linalg.norm(pu - pv)
            G.add_edge(u, v, weight=float(dist))
    return G

def query_object(G, label):
    if label not in G:
        print(f"❌ El label {label} no está en el grafo.")
        return
    coord = G.nodes[label]["coord"]
    # Distancia mínima desde origin usando Dijkstra
    length, path = nx.single_source_dijkstra(G, source="origin", target=label, weight="weight")
    # Encuentra el vecino más cercano (excluyendo origin)
    neighbors = [(nbr, G.edges[label, nbr]["weight"]) for nbr in G[label] if nbr != "origin"]
    closest_obj, closest_dist = min(neighbors, key=lambda x: x[1])
    # Imprime resultados
    print(f"➤ Objeto {label}: coordenadas = {coord}")
    print(f"➤ Distancia mínima from origin = {length:.4f} via path {path}")
    print(f"➤ Objeto más cercano = {closest_obj} a distancia {closest_dist:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Consulta espacial de objetos")
    parser.add_argument("label", type=int, help="Label del objeto COCO a consultar")
    parser.add_argument("--file", default="semantization.json", help="JSON con centroides y GMM")
    args = parser.parse_args()

    centroids = load_semantic(args.file)
    G = build_graph(centroids)
    query_object(G, args.label)

if __name__ == "__main__":
    main()
