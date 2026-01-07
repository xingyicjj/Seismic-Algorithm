"""
Seismic Algorithm - Interactive Demo
交互式演示程序
"""

import time
import sys
import io

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from seismic import SeismicIndex, generate_synthetic_data, generate_synthetic_query, exact_mips, compute_recall


def print_header(title):
    print("\n" + "=" * 70)
    print(title.center(70))
    print("=" * 70)


def print_section(title):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)


def interactive_demo():
    """交互式演示"""

    print_header("Seismic 算法交互式演示")

    print("""
本程序演示 Seismic 算法的核心功能和使用方法。

Seismic 是一个高效的稀疏向量检索算法，特别适合处理学习型稀疏表示。
它结合了倒排索引、几何聚类和智能剪枝等技术，实现了快速而准确的近似检索。
    """)

    # 第1步：生成数据
    print_section("步骤1: 生成稀疏文档集合")

    num_docs = 1000
    vocab_size = 100

    print(f"配置: {num_docs} 个文档，词汇表大小 {vocab_size}")
    print("\n正在生成符合学习型稀疏嵌入特性的合成数据...")

    documents = generate_synthetic_data(
        num_docs=num_docs,
        vocab_size=vocab_size,
        sparsity=0.95,
        random_state=42
    )

    avg_nnz = sum(len(doc) for doc in documents) / len(documents)
    print(f"✓ 完成! 平均每个文档有 {avg_nnz:.1f} 个非零维度")

    # 第2步：构建索引
    print_section("步骤2: 构建 Seismic 索引")

    print("正在构建索引...")
    print("  - 静态剪枝: 只保留每个维度最重要的文档")
    print("  - 几何聚类: 将文档分组到内聚的块中")
    print("  - 摘要生成: 为每个块计算代表性摘要")

    start = time.time()
    index = SeismicIndex(
        lambda_param=100,  # 静态剪枝阈值
        beta=10,           # 块数量
        alpha=0.4          # 摘要保留的质量比例
    )
    index.build_index(documents)
    build_time = time.time() - start

    print(f"✓ 完成! 构建时间: {build_time:.3f}秒")
    print(f"  索引包含 {len(index.inverted_index)} 个维度")

    # 第3步：生成查询
    print_section("步骤3: 生成测试查询")

    print("正在生成稀疏查询向量...")
    query = generate_synthetic_query(
        vocab_size=vocab_size,
        sparsity=0.90,
        random_state=999
    )

    print(f"✓ 完成! 查询有 {len(query)} 个非零维度")
    print(f"  查询向量: {dict(list(query.items())[:5])}... (显示前5个维度)")

    # 第4步：执行检索
    print_section("步骤4: 执行检索")

    k = 10  # 返回前10个结果

    # 使用 Seismic
    print("\n使用 Seismic 算法检索...")
    print(f"  参数: k={k}, cut=20, heap_factor=0.9")

    start = time.time()
    results_seismic = index.query(query, k=k, cut=20, heap_factor=0.9)
    time_seismic = (time.time() - start) * 1000

    print(f"✓ 完成! 查询时间: {time_seismic:.3f} 毫秒")

    # 计算精确结果
    print("\n使用暴力搜索计算精确结果...")

    start = time.time()
    results_exact = exact_mips(documents, query, k=k)
    time_exact = (time.time() - start) * 1000

    print(f"✓ 完成! 查询时间: {time_exact:.3f} 毫秒")

    # 第5步：结果分析
    print_section("步骤5: 结果分析")

    # 计算召回率
    recall = compute_recall(results_seismic, results_exact)

    print(f"\n召回率@{k}: {recall:.2%}")
    print(f"查询速度提升: {time_exact/time_seismic:.2f}x")

    print("\nTop-5 结果对比:")
    print(f"{'排名':>6} | {'Seismic得分':>12} | {'精确得分':>12} | {'文档ID':>8}")
    print("-" * 70)

    for rank in range(min(5, len(results_seismic))):
        seismic_score, seismic_doc_id = results_seismic[rank]
        exact_score, exact_doc_id = results_exact[rank]
        match = "✓" if seismic_doc_id == exact_doc_id else " "

        print(f"{rank+1:>6} | {seismic_score:>12.4f} | {exact_score:>12.4f} | "
              f"{seismic_doc_id:>8} {match}")

    # 第6步：超参数影响
    print_section("步骤6: 超参数影响分析")

    print("\n测试不同 'cut' 参数的影响...")
    print(f"{'cut':>6} | {'召回率':>10} | {'时间(ms)':>10}")
    print("-" * 35)

    for cut in [5, 10, 15, 20, 30]:
        start = time.time()
        results = index.query(query, k=k, cut=cut, heap_factor=0.9)
        elapsed = (time.time() - start) * 1000
        rec = compute_recall(results, results_exact)

        print(f"{cut:>6} | {rec:>10.2%} | {elapsed:>10.3f}")

    # 总结
    print_section("总结")

    print(f"""
Seismic 算法成功完成了检索任务!

关键指标:
  • 召回率: {recall:.1%}
  • 查询延迟: {time_seismic:.3f} ms
  • 加速比: {time_exact/time_seismic:.1f}x
  • 索引构建时间: {build_time:.3f} s

算法优势:
  ✓ 快速: 亚毫秒级查询延迟
  ✓ 准确: 高召回率 (90%+)
  ✓ 可扩展: 支持大规模数据集
  ✓ 灵活: 通过超参数控制准确性和速度的权衡

适用场景:
  • 文档检索系统
  • 推荐系统
  • 问答系统
  • 任何需要快速相似度搜索的应用

查看更多示例:
  • python example_usage.py   - 使用示例集合
  • python benchmark_seismic.py - 完整性能测试

详细信息请参阅 README.md
    """)

    print_header("演示结束")

    print("\n感谢使用 Seismic 算法实现!\n")


if __name__ == "__main__":
    try:
        interactive_demo()
    except KeyboardInterrupt:
        print("\n\n演示被用户中断。")
    except Exception as e:
        print(f"\n\n错误: {e}")
        import traceback
        traceback.print_exc()
