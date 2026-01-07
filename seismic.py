"""
Seismic Algorithm Implementation
Based on "Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations" (SIGIR 2024)
"""

import numpy as np
from typing import Dict, List, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import heapq
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans


@dataclass
class Block:
    """A geometrically-cohesive block in an inverted list"""
    doc_ids: List[int]
    summary_vector: Dict[int, float]  # Sparse summary vector


class SeismicIndex:
    """Seismic index for approximate retrieval over learned sparse representations"""

    def __init__(self, lambda_param: int = 6000, beta: int = 400, alpha: float = 0.4):
        """
        Initialize Seismic index

        Args:
            lambda_param: Maximum length of each inverted list (static pruning)
            beta: Maximum number of blocks per inverted list
            alpha: Fraction of overall importance preserved by each summary
        """
        self.lambda_param = lambda_param
        self.beta = beta
        self.alpha = alpha

        # Data structures
        self.inverted_index: Dict[int, List[Block]] = {}  # coord -> list of blocks
        self.forward_index: List[Dict[int, float]] = []  # doc_id -> sparse vector
        self.num_docs = 0
        self.dimension = 0

    def _alpha_mass_subvector(self, vector: Dict[int, float], alpha: float) -> Dict[int, float]:
        """
        Extract alpha-mass subvector from a sparse vector

        Args:
            vector: Sparse vector as dict of coord -> value
            alpha: Fraction of L1 mass to preserve

        Returns:
            Alpha-mass subvector
        """
        if not vector:
            return {}

        # Sort entries by absolute value
        sorted_entries = sorted(vector.items(), key=lambda x: abs(x[1]), reverse=True)

        # Calculate L1 mass
        l1_mass = sum(abs(v) for v in vector.values())
        target_mass = alpha * l1_mass

        # Keep top entries until we reach target mass
        result = {}
        current_mass = 0.0
        for coord, val in sorted_entries:
            result[coord] = val
            current_mass += abs(val)
            if current_mass >= target_mass:
                break

        return result

    def _create_summary(self, block_docs: List[int], coord: int) -> Dict[int, float]:
        """
        Create a summary vector for a block

        Args:
            block_docs: List of document IDs in the block
            coord: Current coordinate (for which this block exists)

        Returns:
            Summary vector (alpha-mass subvector of max per coordinate)
        """
        # Compute max per coordinate across all docs in block
        max_per_coord = defaultdict(float)

        for doc_id in block_docs:
            doc_vector = self.forward_index[doc_id]
            for c, val in doc_vector.items():
                max_per_coord[c] = max(max_per_coord[c], val)

        # Apply alpha-mass pruning to the summary
        summary = self._alpha_mass_subvector(dict(max_per_coord), self.alpha)

        return summary

    def build_index(self, documents: List[Dict[int, float]]):
        """
        Build Seismic index from a collection of sparse vectors

        Args:
            documents: List of sparse vectors (dict of coord -> value)
        """
        self.num_docs = len(documents)
        self.forward_index = documents

        # Build inverted index
        coord_to_docs = defaultdict(list)

        for doc_id, doc_vector in enumerate(documents):
            for coord, value in doc_vector.items():
                coord_to_docs[coord].append((doc_id, value))

        # Process each coordinate
        for coord, postings in coord_to_docs.items():
            # Sort by value (descending) and apply static pruning
            postings.sort(key=lambda x: x[1], reverse=True)
            postings = postings[:self.lambda_param]

            if not postings:
                continue

            # Extract document vectors for clustering
            doc_ids = [doc_id for doc_id, _ in postings]
            doc_vectors = [self.forward_index[doc_id] for doc_id in doc_ids]

            # Cluster documents into beta blocks
            # For efficiency, we use a simple heuristic-based clustering
            # (in production, you'd use K-Means as described in the paper)

            # Simplified clustering: assign docs to blocks based on value ranges
            # This is a fast approximation of geometric clustering
            num_blocks = min(self.beta, len(doc_ids))

            if num_blocks == 1:
                blocks = [doc_ids]
            else:
                # Use K-Means for geometric clustering
                # Convert sparse vectors to dense for sklearn
                all_coords = set()
                for v in doc_vectors:
                    all_coords.update(v.keys())

                if not all_coords:
                    continue

                # Create feature matrix
                feature_matrix = np.zeros((len(doc_vectors), len(all_coords)))
                coord_to_idx = {c: i for i, c in enumerate(sorted(all_coords))}

                for i, v in enumerate(doc_vectors):
                    for c, val in v.items():
                        feature_matrix[i, coord_to_idx[c]] = val

                # Perform K-Means clustering
                if len(doc_ids) >= num_blocks:
                    kmeans = KMeans(n_clusters=num_blocks, random_state=42, n_init=10)
                    clusters = kmeans.fit_predict(feature_matrix)

                    # Group docs by cluster
                    blocks_dict = defaultdict(list)
                    for doc_id, cluster_id in zip(doc_ids, clusters):
                        blocks_dict[cluster_id].append(doc_id)
                    blocks = list(blocks_dict.values())
                else:
                    blocks = [[doc_id] for doc_id in doc_ids]

            # Create blocks with summaries
            blocks_list = []
            for block_docs in blocks:
                if not block_docs:
                    continue
                summary = self._create_summary(block_docs, coord)
                block = Block(doc_ids=block_docs, summary_vector=summary)
                blocks_list.append(block)

            self.inverted_index[coord] = blocks_list

        self.dimension = len(coord_to_docs)

    def query(self, query_vector: Dict[int, float], k: int = 10,
              cut: int = None, heap_factor: float = 0.9) -> List[Tuple[int, float]]:
        """
        Query the Seismic index

        Args:
            query_vector: Query sparse vector (dict of coord -> value)
            k: Number of results to return
            cut: Number of largest query entries to consider (None = all)
            heap_factor: Correction factor for block pruning

        Returns:
            List of (doc_id, score) tuples for top-k results
        """
        if cut is not None:
            # Keep only top cut entries by value
            query_cut = dict(sorted(query_vector.items(),
                                   key=lambda x: x[1],
                                   reverse=True)[:cut])
        else:
            query_cut = query_vector

        # Min-heap to maintain top-k results
        heap = []

        # Track evaluated documents to avoid duplicates
        evaluated_docs = set()

        # Coordinate-at-a-time traversal
        for coord in query_cut.keys():
            if coord not in self.inverted_index:
                continue

            for block in self.inverted_index[coord]:
                # Compute score with block summary
                block_score = 0.0
                for c, val in block.summary_vector.items():
                    if c in query_cut:
                        block_score += query_cut[c] * val

                # Check if block is worth evaluating
                if len(heap) >= k:
                    min_heap_score = heap[0][0]
                    if block_score < min_heap_score * heap_factor:
                        continue  # Skip this block

                # Evaluate documents in block
                for doc_id in block.doc_ids:
                    if doc_id in evaluated_docs:
                        continue
                    evaluated_docs.add(doc_id)

                    # Compute exact inner product using forward index
                    doc_score = 0.0
                    doc_vector = self.forward_index[doc_id]
                    for c, val in doc_vector.items():
                        if c in query_cut:
                            doc_score += query_cut[c] * val

                    # Insert into heap (min-heap by score, so store negative)
                    if len(heap) < k:
                        heapq.heappush(heap, (doc_score, doc_id))
                    elif doc_score > heap[0][0]:
                        heapq.heapreplace(heap, (doc_score, doc_id))

        # Sort results by score (descending)
        results = sorted(heap, key=lambda x: x[0], reverse=True)

        return results

    def save_index(self, filepath: str):
        """Save index to file (simplified version)"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'inverted_index': self.inverted_index,
                'forward_index': self.forward_index,
                'num_docs': self.num_docs,
                'dimension': self.dimension,
                'lambda_param': self.lambda_param,
                'beta': self.beta,
                'alpha': self.alpha
            }, f)

    def load_index(self, filepath: str):
        """Load index from file (simplified version)"""
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.inverted_index = data['inverted_index']
            self.forward_index = data['forward_index']
            self.num_docs = data['num_docs']
            self.dimension = data['dimension']
            self.lambda_param = data['lambda_param']
            self.beta = data['beta']
            self.alpha = data['alpha']


def generate_synthetic_data(num_docs: int = 1000,
                           vocab_size: int = 100,
                           sparsity: float = 0.95,
                           random_state: int = 42) -> List[Dict[int, float]]:
    """
    Generate synthetic sparse document vectors

    Args:
        num_docs: Number of documents to generate
        vocab_size: Size of vocabulary
        sparsity: Fraction of zeros in vectors
        random_state: Random seed

    Returns:
        List of sparse document vectors
    """
    np.random.seed(random_state)
    documents = []

    for _ in range(num_docs):
        # Determine number of non-zero entries
        nnz = max(1, int(vocab_size * (1 - sparsity)))

        # Randomly select coordinates
        coords = np.random.choice(vocab_size, nnz, replace=False)

        # Generate values (simulating learned sparse embeddings)
        # Use exponential distribution to simulate importance concentration
        values = np.random.exponential(scale=1.0, size=nnz)

        # Create sparse vector
        doc_vector = {int(c): float(v) for c, v in zip(coords, values)}
        documents.append(doc_vector)

    return documents


def generate_synthetic_query(vocab_size: int = 100,
                            sparsity: float = 0.90,
                            random_state: int = None) -> Dict[int, float]:
    """
    Generate a synthetic sparse query vector

    Args:
        vocab_size: Size of vocabulary
        sparsity: Fraction of zeros in query vector
        random_state: Random seed

    Returns:
        Sparse query vector
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Determine number of non-zero entries (queries are typically sparser)
    nnz = max(1, int(vocab_size * (1 - sparsity)))

    # Randomly select coordinates
    coords = np.random.choice(vocab_size, nnz, replace=False)

    # Generate values
    values = np.random.exponential(scale=1.0, size=nnz)

    # Create sparse vector
    query_vector = {int(c): float(v) for c, v in zip(coords, values)}

    return query_vector


def exact_mips(documents: List[Dict[int, float]],
               query_vector: Dict[int, float],
               k: int = 10) -> List[Tuple[int, float]]:
    """
    Compute exact MIPS results (brute force)

    Args:
        documents: List of document vectors
        query_vector: Query vector
        k: Number of results

    Returns:
        List of (doc_id, score) tuples
    """
    scores = []

    for doc_id, doc_vector in enumerate(documents):
        score = 0.0
        for c, val in query_vector.items():
            if c in doc_vector:
                score += val * doc_vector[c]

        scores.append((doc_id, score))

    # Sort and return top-k
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]


def compute_recall(top_k_approx: List[Tuple[float, int]],
                   top_k_exact: List[Tuple[int, float]]) -> float:
    """
    Compute recall@k

    Args:
        top_k_approx: Top-k results from approximate algorithm [(score, doc_id), ...]
        top_k_exact: Top-k results from exact algorithm [(doc_id, score), ...]

    Returns:
        Recall score (0-1)
    """
    exact_ids = set(doc_id for doc_id, _ in top_k_exact)
    approx_ids = set(doc_id for _, doc_id in top_k_approx)

    if not exact_ids:
        return 0.0

    return len(exact_ids & approx_ids) / len(exact_ids)


if __name__ == "__main__":
    print("=" * 60)
    print("Seismic Algorithm Implementation")
    print("=" * 60)

    # Generate synthetic data
    print("\n[1] Generating synthetic sparse document collection...")
    num_docs = 1000
    vocab_size = 100
    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=0.95,
        random_state=42
    )
    print(f"    Generated {len(documents)} documents with vocab size {vocab_size}")

    # Calculate average sparsity
    avg_nnz = sum(len(doc) for doc in documents) / len(documents)
    print(f"    Average non-zero entries per document: {avg_nnz:.2f}")

    # Build index
    print("\n[2] Building Seismic index...")
    index = SeismicIndex(
        lambda_param=100,  # Smaller for synthetic data
        beta=10,
        alpha=0.4
    )
    index.build_index(documents)
    print(f"    Index built successfully!")
    print(f"    Number of indexed coordinates: {len(index.inverted_index)}")

    # Generate test queries
    print("\n[3] Generating test queries...")
    num_queries = 10
    queries = []
    for i in range(num_queries):
        query = generate_synthetic_query(
            vocab_size=vocab_size,
            sparsity=0.90,
            random_state=100 + i
        )
        queries.append(query)
    print(f"    Generated {len(queries)} test queries")

    # Run experiments
    print("\n[4] Running retrieval experiments...")
    k = 10

    total_recall = 0.0
    total_time_seismic = 0.0
    total_time_exact = 0.0

    import time

    for i, query in enumerate(queries):
        # Seismic query
        start = time.time()
        results_seismic = index.query(query, k=k, cut=20, heap_factor=0.9)
        time_seismic = time.time() - start
        total_time_seismic += time_seismic

        # Exact MIPS
        start = time.time()
        results_exact = exact_mips(documents, query, k=k)
        time_exact = time.time() - start
        total_time_exact += time_exact

        # Convert results to correct format (doc_id, score)
        seismic_ids = [doc_id for score, doc_id in results_seismic]
        exact_ids = [doc_id for doc_id, score in results_exact]

        # Compute recall
        recall = compute_recall(results_seismic, results_exact)
        total_recall += recall

        if i < 3:  # Print first 3 queries
            print(f"\n    Query {i + 1}:")
            print(f"      Top-3 Seismic IDs: {seismic_ids[:3]}")
            print(f"      Top-3 Exact IDs:   {exact_ids[:3]}")
            print(f"      Recall@{k}: {recall:.3f}")
            print(f"      Time - Seismic: {time_seismic*1000:.3f}ms, Exact: {time_exact*1000:.3f}ms")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    avg_recall = total_recall / num_queries
    avg_time_seismic = (total_time_seismic / num_queries) * 1000
    avg_time_exact = (total_time_exact / num_queries) * 1000
    speedup = total_time_exact / total_time_seismic

    print(f"\nAverage Recall@{k}:     {avg_recall:.4f}")
    print(f"Average Query Time:")
    print(f"  Seismic:              {avg_time_seismic:.3f} ms")
    print(f"  Exact (brute force):  {avg_time_exact:.3f} ms")
    print(f"  Speedup:              {speedup:.2f}x")

    # Test different hyperparameters
    print("\n" + "=" * 60)
    print("HYPERPARAMETER SENSITIVITY ANALYSIS")
    print("=" * 60)

    test_query = queries[0]
    results_exact = exact_mips(documents, test_query, k=k)

    print(f"\nTesting different cut values:")
    for cut in [5, 10, 15, 20, 30, None]:
        results = index.query(test_query, k=k, cut=cut, heap_factor=0.9)
        recall = compute_recall(results, results_exact)
        cut_str = str(cut) if cut is not None else "all"
        print(f"  cut={cut_str:>4s}: Recall@{k}={recall:.3f}")

    print(f"\nTesting different heap_factor values:")
    for hf in [0.7, 0.8, 0.9, 1.0]:
        results = index.query(test_query, k=k, cut=20, heap_factor=hf)
        recall = compute_recall(results, results_exact)
        print(f"  heap_factor={hf:.1f}: Recall@{k}={recall:.3f}")

    print("\n" + "=" * 60)
    print("IMPLEMENTATION COMPLETE")
    print("=" * 60)
