from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class PairSubgraph:
    nodes: tuple[int, ...]
    edges: tuple[tuple[int, int, int], ...]
    source: int
    target: int


class KnowledgeGraph:
    def __init__(self, triples: list[tuple[int, int, int]], add_inverse: bool = True) -> None:
        edges = list(triples)
        if add_inverse:
            relation_offset = max((r for _, _, r in triples), default=-1) + 1
            edges += [(tail, head, relation + relation_offset) for head, tail, relation in triples]
        self.edges = sorted(set(edges))
        self.outgoing: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.incoming: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for head, tail, relation in self.edges:
            self.outgoing[head].append((tail, relation))
            self.incoming[tail].append((head, relation))

    @staticmethod
    def _distance(adjacency: dict[int, list[tuple[int, int]]], start: int, depth: int) -> dict[int, int]:
        distance = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if distance[node] == depth:
                continue
            for neighbor, _ in adjacency.get(node, []):
                if neighbor not in distance:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        return distance

    def path_subgraph(self, source: int, target: int, max_length: int = 3) -> PairSubgraph:
        from_source = self._distance(self.outgoing, source, max_length)
        to_target = self._distance(self.incoming, target, max_length)
        selected = {
            node
            for node, left in from_source.items()
            if node in to_target and left + to_target[node] <= max_length
        }
        selected.update((source, target))
        edges = tuple(
            edge for edge in self.edges if edge[0] in selected and edge[1] in selected
            and from_source.get(edge[0], max_length + 1) + 1 + to_target.get(edge[1], max_length + 1) <= max_length
        )
        nodes = tuple(sorted(selected))
        local = {node: index for index, node in enumerate(nodes)}
        local_edges = tuple((local[h], local[t], r) for h, t, r in edges)
        return PairSubgraph(nodes, local_edges, local[source], local[target])
