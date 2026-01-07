"""
Seismic Algorithm - Usage Examples
演示如何使用 Seismic 算法进行不同场景的稀疏向量检索
"""

import numpy as np
from seismic import SeismicIndex, generate_synthetic_data, generate_synthetic_query


def example_1_basic_usage():
    """示例1: 基本使用"""
    print("=" * 70)
    print("示例1: 基本使用")
    print("=" * 70)

    # 创建一些简单的稀疏文档向量
    documents = [
        {0: 1.5, 5: 2.3, 10: 0.8, 15: 0.5},  # 文档0
        {1: 0.9, 5: 1.2, 15: 3.1, 20: 1.0},  # 文档1
        {0: 2.1, 10: 1.5, 25: 2.0},           # 文档2
        {5: 0.7, 15: 1.8, 20: 2.5, 30: 0.3}, # 文档3
        {1: 1.1, 10: 0.9, 25: 1.2, 30: 1.5}, # 文档4
    ]

    print(f"\n文档集合: {len(documents)} 个文档")
    for i, doc in enumerate(documents):
        print(f"  文档 {i}: {doc}")

    # 构建索引
    print("\n构建 Seismic 索引...")
    index = SeismicIndex(lambda_param=10, beta=2, alpha=0.4)
    index.build_index(documents)
    print("索引构建完成!")

    # 创建查询
    query = {0: 1.0, 5: 2.0, 10: 0.5, 15: 1.0}
    print(f"\n查询向量: {query}")

    # 执行查询
    print("\n执行查询...")
    results = index.query(query, k=3, cut=10, heap_factor=0.9)

    # 显示结果
    print("\nTop-3 结果:")
    for rank, (score, doc_id) in enumerate(results, 1):
        print(f"  {rank}. 文档 {doc_id} - 得分: {score:.4f}")
        print(f"     内容: {documents[doc_id]}")


def example_2_text_documents():
    """示例2: 文本文档检索（模拟）"""
    print("\n" + "=" * 70)
    print("示例2: 文本文档检索（使用TF-IDF风格的稀疏向量）")
    print("=" * 70)

    # 模拟: 假设我们有一个词汇表，每个词对应一个维度
    # 维度 0-9 对应不同的词

    # 文档集合（用词ID表示）
    documents = [
        # 文档0: "machine learning python"
        {0: 0.5, 1: 0.8, 2: 0.3},

        # 文档1: "deep learning neural networks"
        {1: 0.6, 3: 0.9, 4: 0.7, 5: 0.4},

        # 文档2: "python programming data science"
        {0: 0.7, 2: 0.9, 6: 0.5, 7: 0.6},

        # 文档3: "machine learning algorithms"
        {0: 0.8, 1: 0.7, 8: 0.5},

        # 文档4: "deep learning python tensorflow"
        {0: 0.4, 2: 0.6, 3: 0.8, 9: 0.7},
    ]

    print(f"\n文档集合: {len(documents)} 个文档")

    # 构建索引
    print("\n构建索引...")
    index = SeismicIndex(lambda_param=10, beta=3, alpha=0.4)
    index.build_index(documents)

    # 查询1: "machine learning"
    query1 = {0: 0.9, 1: 0.8}
    print("\n查询1: 'machine learning'")
    results1 = index.query(query1, k=3, cut=5, heap_factor=0.9)
    print("Top-3 匹配文档:")
    for rank, (score, doc_id) in enumerate(results1, 1):
        print(f"  {rank}. 文档 {doc_id} - 相关性得分: {score:.4f}")

    # 查询2: "python deep learning"
    query2 = {0: 0.5, 2: 0.7, 3: 0.9}
    print("\n查询2: 'python deep learning'")
    results2 = index.query(query2, k=3, cut=5, heap_factor=0.9)
    print("Top-3 匹配文档:")
    for rank, (score, doc_id) in enumerate(results2, 1):
        print(f"  {rank}. 文档 {doc_id} - 相关性得分: {score:.4f}")


def example_3_hyperparameter_tuning():
    """示例3: 超参数调优"""
    print("\n" + "=" * 70)
    print("示例3: 超参数调优")
    print("=" * 70)

    # 生成测试数据
    print("\n生成测试数据...")
    documents = generate_synthetic_data(
        num_docs=500,
        vocab_size=50,
        sparsity=0.94,
        random_state=42
    )
    query = generate_synthetic_query(
        vocab_size=50,
        sparsity=0.90,
        random_state=999
    )

    # 计算精确结果（用于对比）
    from seismic import exact_mips, compute_recall
    exact_results = exact_mips(documents, query, k=10)

    # 测试不同的超参数组合
    configs = [
        {"name": "快速模式", "lambda_param": 30, "beta": 3, "alpha": 0.3, "cut": 10},
        {"name": "平衡模式", "lambda_param": 50, "beta": 5, "alpha": 0.4, "cut": 15},
        {"name": "精确模式", "lambda_param": 80, "beta": 8, "alpha": 0.5, "cut": 25},
    ]

    print(f"\n{'配置':>10} | {'召回率':>8} | {'查询时间(ms)':>12}")
    print("-" * 70)

    import time
    for config in configs:
        name = config["name"]
        lambda_param = config["lambda_param"]
        beta = config["beta"]
        alpha = config["alpha"]
        cut = config["cut"]

        # 构建索引
        index = SeismicIndex(lambda_param=lambda_param, beta=beta, alpha=alpha)
        index.build_index(documents)

        # 查询并计时
        start = time.time()
        results = index.query(query, k=10, cut=cut, heap_factor=0.9)
        elapsed = (time.time() - start) * 1000

        # 计算召回率
        recall = compute_recall(results, exact_results)

        print(f"{name:>10} | {recall:>8.4f} | {elapsed:>12.3f}")


def example_4_batch_queries():
    """示例4: 批量查询处理"""
    print("\n" + "=" * 70)
    print("示例4: 批量查询处理")
    print("=" * 70)

    # 生成数据
    print("\n生成数据...")
    num_docs = 1000
    vocab_size = 100
    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=0.95,
        random_state=42
    )

    # 构建索引
    print("构建索引...")
    index = SeismicIndex(lambda_param=80, beta=8, alpha=0.4)
    index.build_index(documents)
    print(f"索引构建完成! 包含 {len(index.inverted_index)} 个维度")

    # 生成多个查询
    print("\n生成查询...")
    num_queries = 10
    queries = []
    for i in range(num_queries):
        query = generate_synthetic_query(
            vocab_size=vocab_size,
            sparsity=0.90,
            random_state=100+i
        )
        queries.append(query)

    # 批量处理查询
    print(f"\n处理 {num_queries} 个查询...")
    k = 5

    import time
    start_time = time.time()

    all_results = []
    for i, query in enumerate(queries):
        results = index.query(query, k=k, cut=20, heap_factor=0.9)
        all_results.append(results)

    total_time = time.time() - start_time

    print(f"完成!")
    print(f"  总时间: {total_time*1000:.3f} ms")
    print(f"  平均时间: {(total_time/num_queries)*1000:.3f} ms/query")
    print(f"  吞吐量: {num_queries/total_time:.1f} queries/sec")

    # 显示部分结果
    print("\n前3个查询的Top-3结果:")
    for i in range(min(3, num_queries)):
        print(f"\n查询 {i+1}:")
        for rank, (score, doc_id) in enumerate(all_results[i][:3], 1):
            print(f"  {rank}. 文档 {doc_id}: {score:.4f}")


def example_5_index_statistics():
    """示例5: 索引统计分析"""
    print("\n" + "=" * 70)
    print("示例5: 索引统计分析")
    print("=" * 70)

    # 生成数据
    print("\n生成数据...")
    documents = generate_synthetic_data(
        num_docs=1000,
        vocab_size=100,
        sparsity=0.95,
        random_state=42
    )

    # 构建索引
    print("构建索引...")
    index = SeismicIndex(lambda_param=100, beta=10, alpha=0.4)
    index.build_index(documents)

    # 统计索引信息
    print("\n索引统计:")
    print(f"  文档数量: {index.num_docs}")
    print(f"  维度数量: {index.dimension}")
    print(f"  索引维度数: {len(index.inverted_index)}")

    # 统计块的数量
    total_blocks = sum(len(blocks) for blocks in index.inverted_index.values())
    print(f"  总块数: {total_blocks}")

    # 统计每个维度的平均块数
    avg_blocks = total_blocks / len(index.inverted_index) if index.inverted_index else 0
    print(f"  平均每维度块数: {avg_blocks:.2f}")

    # 统计摘要向量的大小
    if index.inverted_index:
        sample_coord = list(index.inverted_index.keys())[0]
        sample_blocks = index.inverted_index[sample_coord]
        if sample_blocks:
            summary_sizes = [len(block.summary_vector) for block in sample_blocks]
            print(f"  摘要向量大小范围: {min(summary_sizes)} - {max(summary_sizes)}")

    # 文档统计
    doc_sizes = [len(doc) for doc in documents]
    print(f"\n文档统计:")
    print(f"  平均非零维度数: {np.mean(doc_sizes):.2f}")
    print(f"  最小非零维度数: {min(doc_sizes)}")
    print(f"  最大非零维度数: {max(doc_sizes)}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Seismic 算法使用示例集")
    print("=" * 70)

    # 运行所有示例
    example_1_basic_usage()
    example_2_text_documents()
    example_3_hyperparameter_tuning()
    example_4_batch_queries()
    example_5_index_statistics()

    print("\n" + "=" * 70)
    print("所有示例运行完成!")
    print("=" * 70)
