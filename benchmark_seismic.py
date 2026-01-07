"""
Comprehensive Benchmark for Seismic Algorithm
Tests scalability, accuracy, and performance on various dataset sizes
"""

import numpy as np
import time
from seismic import (
    SeismicIndex,
    generate_synthetic_data,
    generate_synthetic_query,
    exact_mips,
    compute_recall
)


def benchmark_scalability():
    """Test Seismic on different dataset sizes"""
    print("=" * 80)
    print("SCALABILITY BENCHMARK")
    print("=" * 80)

    configs = [
        {"num_docs": 500, "vocab_size": 100, "lambda_param": 50, "beta": 5},
        {"num_docs": 1000, "vocab_size": 100, "lambda_param": 100, "beta": 10},
        {"num_docs": 2000, "vocab_size": 200, "lambda_param": 150, "beta": 15},
        {"num_docs": 5000, "vocab_size": 200, "lambda_param": 200, "beta": 20},
    ]

    results = []

    for config in configs:
        num_docs = config["num_docs"]
        vocab_size = config["vocab_size"]
        lambda_param = config["lambda_param"]
        beta = config["beta"]

        print(f"\n--- Dataset: {num_docs} docs, vocab size {vocab_size} ---")

        # Generate data
        print("  Generating data...")
        documents = generate_synthetic_data(
            num_docs=num_docs,
            vocab_size=vocab_size,
            sparsity=0.95,
            random_state=42
        )

        # Build index
        print("  Building index...")
        start = time.time()
        index = SeismicIndex(lambda_param=lambda_param, beta=beta, alpha=0.4)
        index.build_index(documents)
        build_time = time.time() - start
        print(f"    Build time: {build_time:.3f}s")

        # Generate queries
        num_queries = 20
        queries = []
        for i in range(num_queries):
            query = generate_synthetic_query(
                vocab_size=vocab_size,
                sparsity=0.90,
                random_state=100 + i
            )
            queries.append(query)

        # Benchmark queries
        k = 10
        total_recall = 0.0
        total_time_seismic = 0.0
        total_time_exact = 0.0

        for query in queries:
            # Seismic
            start = time.time()
            results_seismic = index.query(query, k=k, cut=min(30, vocab_size), heap_factor=0.9)
            time_seismic = time.time() - start
            total_time_seismic += time_seismic

            # Exact
            start = time.time()
            results_exact = exact_mips(documents, query, k=k)
            time_exact = time.time() - start
            total_time_exact += time_exact

            # Recall
            recall = compute_recall(results_seismic, results_exact)
            total_recall += recall

        avg_recall = total_recall / num_queries
        avg_time_seismic = (total_time_seismic / num_queries) * 1000
        avg_time_exact = (total_time_exact / num_queries) * 1000
        speedup = total_time_exact / total_time_seismic

        print(f"  Results:")
        print(f"    Avg Recall@{k}:     {avg_recall:.4f}")
        print(f"    Avg Query Time:")
        print(f"      Seismic:          {avg_time_seismic:.3f} ms")
        print(f"      Exact:            {avg_time_exact:.3f} ms")
        print(f"    Speedup:            {speedup:.2f}x")

        results.append({
            "num_docs": num_docs,
            "build_time": build_time,
            "avg_recall": avg_recall,
            "avg_time_seismic": avg_time_seismic,
            "avg_time_exact": avg_time_exact,
            "speedup": speedup
        })

    # Summary
    print("\n" + "=" * 80)
    print("SCALABILITY SUMMARY")
    print("=" * 80)
    print(f"{'Docs':>6} | {'Build (s)':>9} | {'Recall':>6} | {'Seismic (ms)':>12} | {'Exact (ms)':>10} | {'Speedup':>8}")
    print("-" * 80)
    for r in results:
        print(f"{r['num_docs']:>6} | {r['build_time']:>9.3f} | {r['avg_recall']:>6.4f} | "
              f"{r['avg_time_seismic']:>12.3f} | {r['avg_time_exact']:>10.3f} | {r['speedup']:>8.2f}x")


def benchmark_accuracy_vs_speed():
    """Test accuracy-speed trade-off with different hyperparameters"""
    print("\n" + "=" * 80)
    print("ACCURACY VS SPEED TRADE-OFF")
    print("=" * 80)

    # Generate fixed dataset
    num_docs = 2000
    vocab_size = 150
    print(f"\nDataset: {num_docs} docs, vocab size {vocab_size}")

    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=0.95,
        random_state=42
    )

    # Generate queries
    num_queries = 30
    queries = []
    for i in range(num_queries):
        query = generate_synthetic_query(
            vocab_size=vocab_size,
            sparsity=0.90,
            random_state=100 + i
        )
        queries.append(query)

    # Test different hyperparameter combinations
    configs = [
        {"lambda_param": 50, "beta": 5, "alpha": 0.3, "cut": 10, "name": "Aggressive"},
        {"lambda_param": 100, "beta": 10, "alpha": 0.4, "cut": 20, "name": "Balanced"},
        {"lambda_param": 150, "beta": 15, "alpha": 0.5, "cut": 30, "name": "Conservative"},
    ]

    k = 10
    results = []

    for config in configs:
        lambda_param = config["lambda_param"]
        beta = config["beta"]
        alpha = config["alpha"]
        cut = config["cut"]
        name = config["name"]

        print(f"\n--- Config: {name} (λ={lambda_param}, β={beta}, α={alpha}, cut={cut}) ---")

        # Build index
        index = SeismicIndex(lambda_param=lambda_param, beta=beta, alpha=alpha)
        index.build_index(documents)

        # Benchmark
        total_recall = 0.0
        total_time_seismic = 0.0

        for query in queries:
            start = time.time()
            results_seismic = index.query(query, k=k, cut=cut, heap_factor=0.9)
            time_seismic = time.time() - start
            total_time_seismic += time_seismic

            # Get exact results once (they're the same for all configs)
            if len(results) == 0 and config == configs[0]:
                results_exact = exact_mips(documents, query, k=k)

            recall = compute_recall(results_seismic, results_exact)
            total_recall += recall

        avg_recall = total_recall / num_queries
        avg_time_seismic = (total_time_seismic / num_queries) * 1000

        print(f"  Avg Recall@{k}:     {avg_recall:.4f}")
        print(f"  Avg Query Time:     {avg_time_seismic:.3f} ms")

        results.append({
            "name": name,
            "avg_recall": avg_recall,
            "avg_time_seismic": avg_time_seismic
        })

    # Compare with exact
    print(f"\n--- Exact (Brute Force) ---")
    total_time_exact = 0.0
    for query in queries:
        start = time.time()
        exact_mips(documents, query, k=k)
        time_exact = time.time() - start
        total_time_exact += time_exact
    avg_time_exact = (total_time_exact / num_queries) * 1000
    print(f"  Avg Query Time:     {avg_time_exact:.3f} ms")

    # Summary table
    print("\n" + "=" * 80)
    print("ACCURACY-SPEED SUMMARY")
    print("=" * 80)
    print(f"{'Config':>15} | {'Recall@10':>10} | {'Time (ms)':>10} | {'Speedup':>8}")
    print("-" * 80)
    for r in results:
        speedup = avg_time_exact / r['avg_time_seismic']
        print(f"{r['name']:>15} | {r['avg_recall']:>10.4f} | {r['avg_time_seismic']:>10.3f} | {speedup:>8.2f}x")
    print(f"{'Exact':>15} | {'1.0000':>10} | {avg_time_exact:>10.3f} | {'1.00':>8}x")


def benchmark_cut_sensitivity():
    """Analyze sensitivity to the 'cut' parameter"""
    print("\n" + "=" * 80)
    print("CUT PARAMETER SENSITIVITY")
    print("=" * 80)

    # Generate dataset
    num_docs = 1500
    vocab_size = 150
    print(f"\nDataset: {num_docs} docs, vocab size {vocab_size}")

    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=0.95,
        random_state=42
    )

    # Build index
    index = SeismicIndex(lambda_param=100, beta=10, alpha=0.4)
    index.build_index(documents)

    # Generate test query
    query = generate_synthetic_query(vocab_size=vocab_size, sparsity=0.90, random_state=999)
    results_exact = exact_mips(documents, query, k=10)

    k = 10
    cut_values = [5, 10, 15, 20, 25, 30, 40, 50, None]

    print(f"\n{'cut':>6} | {'Recall@10':>10} | {'Time (ms)':>10}")
    print("-" * 40)

    for cut in cut_values:
        # Time multiple queries for accuracy
        times = []
        recalls = []

        for _ in range(10):
            start = time.time()
            results_seismic = index.query(query, k=k, cut=cut, heap_factor=0.9)
            time_seismic = (time.time() - start) * 1000
            times.append(time_seismic)

            recall = compute_recall(results_seismic, results_exact)
            recalls.append(recall)

        avg_time = np.mean(times)
        avg_recall = np.mean(recalls)

        cut_str = str(cut) if cut is not None else "all"
        print(f"{cut_str:>6} | {avg_recall:>10.4f} | {avg_time:>10.3f}")


def benchmark_realistic_scenario():
    """Simulate a more realistic information retrieval scenario"""
    print("\n" + "=" * 80)
    print("REALISTIC SCENARIO BENCHMARK")
    print("=" * 80)

    # Larger dataset with more realistic sparsity
    num_docs = 5000
    vocab_size = 500
    doc_sparsity = 0.96  # Documents are ~96% sparse
    query_sparsity = 0.92  # Queries are ~92% sparse

    print(f"\nDataset: {num_docs} docs, vocab size {vocab_size}")
    print(f"  Document sparsity: {doc_sparsity*100:.1f}%")
    print(f"  Query sparsity: {query_sparsity*100:.1f}%")

    # Generate data
    print("\nGenerating data...")
    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=doc_sparsity,
        random_state=42
    )

    avg_doc_nnz = sum(len(doc) for doc in documents) / len(documents)
    print(f"  Average non-zero entries per document: {avg_doc_nnz:.1f}")

    # Build index
    print("\nBuilding Seismic index...")
    start = time.time()
    index = SeismicIndex(lambda_param=300, beta=30, alpha=0.4)
    index.build_index(documents)
    build_time = time.time() - start
    print(f"  Build time: {build_time:.3f}s")
    print(f"  Number of indexed coordinates: {len(index.inverted_index)}")

    # Generate queries
    print("\nGenerating queries...")
    num_queries = 50
    queries = []
    for i in range(num_queries):
        query = generate_synthetic_query(
            vocab_size=vocab_size,
            sparsity=query_sparsity,
            random_state=100 + i
        )
        queries.append(query)

    avg_query_nnz = sum(len(q) for q in queries) / len(queries)
    print(f"  Average non-zero entries per query: {avg_query_nnz:.1f}")

    # Benchmark
    print(f"\nRunning {num_queries} queries...")
    k = 10
    total_recall = 0.0
    total_time_seismic = 0.0
    total_time_exact = 0.0

    for i, query in enumerate(queries):
        # Seismic
        start = time.time()
        results_seismic = index.query(query, k=k, cut=50, heap_factor=0.9)
        time_seismic = time.time() - start
        total_time_seismic += time_seismic

        # Exact
        start = time.time()
        results_exact = exact_mips(documents, query, k=k)
        time_exact = time.time() - start
        total_time_exact += time_exact

        # Recall
        recall = compute_recall(results_seismic, results_exact)
        total_recall += recall

        # Print progress
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{num_queries} queries...")

    avg_recall = total_recall / num_queries
    avg_time_seismic = (total_time_seismic / num_queries) * 1000
    avg_time_exact = (total_time_exact / num_queries) * 1000
    speedup = total_time_exact / total_time_seismic

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Average Recall@{k}:             {avg_recall:.4f}")
    print(f"Average Query Time:")
    print(f"  Seismic:                      {avg_time_seismic:.3f} ms")
    print(f"  Exact (brute force):          {avg_time_exact:.3f} ms")
    print(f"Speedup:                        {speedup:.2f}x")
    print(f"\nIndex Build Time:              {build_time:.3f}s")


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("SEISMIC ALGORITHM - COMPREHENSIVE BENCHMARK")
    print("=" * 80)

    # Run all benchmarks
    benchmark_scalability()
    benchmark_accuracy_vs_speed()
    benchmark_cut_sensitivity()
    benchmark_realistic_scenario()

    print("\n" + "=" * 80)
    print("ALL BENCHMARKS COMPLETE")
    print("=" * 80)
