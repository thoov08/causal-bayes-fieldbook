"""Small DAG helpers on top of networkx and matplotlib (no Graphviz needed)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx


def graph(edges) -> nx.DiGraph:
    g = nx.DiGraph(list(edges))
    if not nx.is_directed_acyclic_graph(g):
        raise ValueError("Not a DAG: the edges contain a cycle.")
    return g


def to_dot(edges, latent=()) -> str:
    """DOT string for DoWhy. Latent nodes are kept: DoWhy treats nodes that are
    not columns of the data as unobserved."""
    body = ";".join(f"{a}->{b}" for a, b in edges)
    return "digraph{" + body + "}"


def dsep(edges, x, y, given=()) -> bool:
    """True if x and y are d-separated given `given`."""
    as_set = lambda v: {v} if isinstance(v, str) else set(v)
    return nx.is_d_separator(graph(edges), as_set(x), as_set(y), as_set(given))


def backdoor_paths(edges, treatment, outcome):
    """All paths between treatment and outcome that start with an arrow INTO treatment."""
    g = graph(edges)
    und = g.to_undirected()
    return [p for p in nx.all_simple_paths(und, treatment, outcome) if g.has_edge(p[1], p[0])]


def is_valid_backdoor_set(edges, treatment, outcome, adjust=()) -> bool:
    """Backdoor criterion: no descendant of treatment in the set, and the set blocks
    every backdoor path."""
    g = graph(edges)
    adjust = set(adjust)
    if adjust & nx.descendants(g, treatment):
        return False
    g2 = g.copy()
    g2.remove_edges_from(list(g.out_edges(treatment)))
    return nx.is_d_separator(g2, {treatment}, {outcome}, adjust)


def draw(edges, latent=(), treatment=None, outcome=None, adjusted=(), pos=None,
         figsize=(7, 3.6), title=None):
    """Draw a DAG. Latent nodes are dashed, treatment/outcome filled, adjusted nodes boxed."""
    g = graph(edges)
    if pos is None:
        # Placed by hand: nx.multipartite_layout orders nodes differently from run to run.
        layers = [list(nodes) for nodes in nx.topological_generations(g)]
        pos = {node: (x, (len(nodes) - 1) / 2 - y) for x, nodes in enumerate(layers) for y, node in enumerate(nodes)}
    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, arrowsize=14, node_size=2600,
                           edge_color="#667085", width=1.3, connectionstyle="arc3,rad=0.06")
    for node in g.nodes:
        face = "#ffffff"
        if node == treatment:
            face = "#cfe3ff"
        elif node == outcome:
            face = "#ffe0c2"
        is_latent = node in latent
        ax.text(*pos[node], node.replace("_", "\n"), ha="center", va="center", fontsize=9,
                color="#667085" if is_latent else "#101828",
                bbox=dict(boxstyle="square,pad=0.5" if node in adjusted else "round,pad=0.45",
                          fc=face, ec="#101828" if node in adjusted else "#667085",
                          lw=2.0 if node in adjusted else 1.0,
                          ls="--" if is_latent else "-"))
    if title:
        ax.set_title(title, fontsize=11, loc="left")
    ax.margins(0.18)
    ax.axis("off")
    fig.tight_layout()
    return fig
