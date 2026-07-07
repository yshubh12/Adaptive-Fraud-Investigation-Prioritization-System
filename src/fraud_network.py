"""
Fraud Network Analysis using NetworkX.

Builds a transaction graph where nodes are entities (cards, emails,
devices, addresses) and edges connect entities that share transactions.

Used to detect:
  - Fraud rings (clusters of connected fraudulent entities)
  - Network-based risk (how connected is an entity to known fraud)
  - Community detection (Louvain algorithm)
"""

import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

try:
    import community as community_louvain
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False


def build_fraud_network(df: pd.DataFrame, max_edges: int = 50000) -> nx.Graph:
    """
    Build a fraud network graph from transaction data.
    
    Nodes: Entities (card1, P_emaildomain, addr1, DeviceInfo)
    Edges: Shared transactions between entities
    
    Args:
        df: Transaction DataFrame
        max_edges: Maximum edges to keep (for performance)
    
    Returns:
        NetworkX Graph
    """
    print("\n  Building fraud network graph ...")

    G = nx.Graph()

    # Use a sample for performance if dataset is large
    if len(df) > 100000:
        sample = df.sample(n=100000, random_state=42)
    else:
        sample = df

    # Build edges between entity pairs that share a transaction
    entity_cols = ["card1", "P_emaildomain", "addr1"]
    available_cols = [c for c in entity_cols if c in sample.columns]

    edge_count = 0
    for _, row in sample.iterrows():
        entities = []
        for col in available_cols:
            val = row.get(col)
            if pd.notna(val):
                node_id = f"{col}:{val}"
                entities.append(node_id)

                # Add node attributes
                if not G.has_node(node_id):
                    G.add_node(
                        node_id,
                        entity_type=col,
                        entity_value=str(val),
                        tx_count=0,
                        fraud_count=0,
                    )

                G.nodes[node_id]["tx_count"] += 1
                if "isFraud" in row and row["isFraud"] == 1:
                    G.nodes[node_id]["fraud_count"] += 1

        # Connect all entities in this transaction
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                if G.has_edge(entities[i], entities[j]):
                    G[entities[i]][entities[j]]["weight"] += 1
                else:
                    G.add_edge(entities[i], entities[j], weight=1)
                    edge_count += 1

                if edge_count >= max_edges:
                    break
            if edge_count >= max_edges:
                break
        if edge_count >= max_edges:
            break

    print(f"    Nodes: {G.number_of_nodes():,}")
    print(f"    Edges: {G.number_of_edges():,}")

    return G


def detect_communities(G: nx.Graph) -> dict:
    """
    Detect fraud communities using Louvain algorithm.
    
    Returns:
        Dictionary mapping node → community_id
    """
    print("  Detecting communities ...")

    if HAS_LOUVAIN and G.number_of_nodes() > 0:
        partition = community_louvain.best_partition(G)
        n_communities = len(set(partition.values()))
        print(f"    Found {n_communities} communities")
        return partition
    else:
        print("    python-louvain not available, using connected components")
        partition = {}
        for i, component in enumerate(nx.connected_components(G)):
            for node in component:
                partition[node] = i
        print(f"    Found {len(set(partition.values()))} connected components")
        return partition


def compute_network_features(G: nx.Graph, partition: dict) -> pd.DataFrame:
    """
    Compute network-based risk features for each node.
    
    Features:
      - degree_centrality: How connected is this entity
      - fraud_neighbor_ratio: % of neighbors involved in fraud
      - community_fraud_rate: Fraud rate within the community
      - pagerank: PageRank importance score
    """
    print("  Computing network features ...")

    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    # Degree centrality
    degree_cent = nx.degree_centrality(G)

    # PageRank
    try:
        pagerank = nx.pagerank(G, max_iter=50)
    except Exception:
        pagerank = {n: 0 for n in G.nodes()}

    # Compute fraud neighbor ratio for each node
    network_data = []
    for node in G.nodes():
        node_data = G.nodes[node]
        neighbors = list(G.neighbors(node))

        # Fraud neighbor ratio
        if neighbors:
            neighbor_fraud = sum(
                G.nodes[n].get("fraud_count", 0) for n in neighbors
            )
            neighbor_total = sum(
                G.nodes[n].get("tx_count", 1) for n in neighbors
            )
            fraud_neighbor_ratio = neighbor_fraud / max(neighbor_total, 1)
        else:
            fraud_neighbor_ratio = 0

        # Community fraud rate
        community_id = partition.get(node, 0)
        community_nodes = [n for n, c in partition.items() if c == community_id]
        community_fraud = sum(G.nodes[n].get("fraud_count", 0) for n in community_nodes if n in G)
        community_total = sum(G.nodes[n].get("tx_count", 1) for n in community_nodes if n in G)
        community_fraud_rate = community_fraud / max(community_total, 1)

        network_data.append({
            "node_id": node,
            "entity_type": node_data.get("entity_type", "unknown"),
            "entity_value": node_data.get("entity_value", "unknown"),
            "degree_centrality": degree_cent.get(node, 0),
            "pagerank": pagerank.get(node, 0),
            "fraud_neighbor_ratio": fraud_neighbor_ratio,
            "community_id": community_id,
            "community_fraud_rate": community_fraud_rate,
            "tx_count": node_data.get("tx_count", 0),
            "fraud_count": node_data.get("fraud_count", 0),
            "n_neighbors": len(neighbors),
        })

    network_df = pd.DataFrame(network_data)
    print(f"    Network features computed for {len(network_df)} nodes")

    return network_df


def merge_network_features(
    df: pd.DataFrame,
    network_df: pd.DataFrame,
    entity_col: str = "card1"
) -> pd.DataFrame:
    """
    Merge network features back into the main transaction DataFrame.
    """
    if network_df.empty:
        df["network_risk_score"] = 0
        df["fraud_neighbor_ratio"] = 0
        df["community_fraud_rate"] = 0
        return df

    # Filter to the entity type we're merging on
    entity_features = network_df[
        network_df["entity_type"] == entity_col
    ].copy()

    if entity_features.empty:
        df["network_risk_score"] = 0
        df["fraud_neighbor_ratio"] = 0
        df["community_fraud_rate"] = 0
        return df

    entity_features["entity_value"] = entity_features["entity_value"].astype(
        df[entity_col].dtype
    )

    merge_cols = [
        "entity_value", "degree_centrality", "pagerank",
        "fraud_neighbor_ratio", "community_fraud_rate", "community_id"
    ]
    available = [c for c in merge_cols if c in entity_features.columns]

    df = df.merge(
        entity_features[available],
        left_on=entity_col,
        right_on="entity_value",
        how="left"
    )

    if "entity_value" in df.columns:
        df.drop("entity_value", axis=1, inplace=True)

    # Compute composite network risk score
    df["network_risk_score"] = (
        0.4 * df.get("fraud_neighbor_ratio", 0).fillna(0) +
        0.3 * df.get("community_fraud_rate", 0).fillna(0) +
        0.3 * df.get("degree_centrality", 0).fillna(0)
    ).clip(0, 1)

    # Fill NaN
    for col in ["fraud_neighbor_ratio", "community_fraud_rate",
                 "degree_centrality", "pagerank", "network_risk_score"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


def get_fraud_subgraph(G: nx.Graph, min_fraud_rate: float = 0.1) -> nx.Graph:
    """
    Extract a subgraph containing only nodes with significant fraud activity.
    Useful for dashboard visualization.
    """
    fraud_nodes = [
        n for n in G.nodes()
        if G.nodes[n].get("fraud_count", 0) / max(G.nodes[n].get("tx_count", 1), 1)
        >= min_fraud_rate
        and G.nodes[n].get("tx_count", 0) >= 3
    ]

    subgraph = G.subgraph(fraud_nodes).copy()
    return subgraph


def run_network_analysis(df: pd.DataFrame) -> tuple:
    """
    Run the complete network analysis pipeline.
    
    Returns:
        (graph, network_features_df, partition)
    """
    print("\n" + "=" * 60)
    print("  FRAUD NETWORK ANALYSIS")
    print("=" * 60)

    G = build_fraud_network(df)
    partition = detect_communities(G)
    network_df = compute_network_features(G, partition)

    print("\n  ✓ Network analysis complete!")
    return G, network_df, partition


if __name__ == "__main__":
    from src.data_loader import load_train_data

    print("\n=== Fraud Network Test ===\n")
    train = load_train_data()

    # Use a small sample for testing
    sample = train.head(10000)
    G, network_df, partition = run_network_analysis(sample)

    print(f"\nNetwork stats:")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    print(f"  Communities: {len(set(partition.values()))}")
