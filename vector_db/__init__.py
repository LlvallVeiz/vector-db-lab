"""vector-db-lab: an approximate nearest-neighbour vector database lab.

Exact brute-force kNN (ground truth), HNSW and IVF indexes built from
scratch, synthetic clustered data, recall/latency evaluation and JSON
persistence.  See README.md for the theory and CLI usage.
"""

from .dataset import make_clustered, make_payloads, make_queries
from .evaluation import benchmark, evaluate_index, format_benchmark, recall_at_k
from .exact import ExactIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex, kmeans
from .metrics import METRICS, batch_distances, distance, pairwise_distances
from .persistence import load_index, save_index

__all__ = [
    "METRICS", "ExactIndex", "HNSWIndex", "IVFIndex", "batch_distances",
    "benchmark", "distance", "evaluate_index", "format_benchmark", "kmeans",
    "load_index", "make_clustered", "make_payloads", "make_queries",
    "pairwise_distances", "recall_at_k", "save_index",
]
__version__ = "0.1.0"
