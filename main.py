
import argparse
import sys
import time
from pathlib import Path
import logging
import json

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.preprocessing import VideoPreprocessingPipeline
from src.retrieval import VideoRetrievalPipeline
from src.llm import VideoQAPipeline, QARequest, QAResponse, AdvancedFeatures
from config import get_config, ensure_directories
from pydantic_settings import BaseSettings

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="VideoQA Intelligence System - 智能视频预处理系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py --video test_video.mp4
  python main.py --video-dir ./videos --output ./outputs
  python main.py --test  # 运行测试模式
        """
    )
    
    parser.add_argument(
        "--video", "-v",
        type=str,
        help="单个视频文件路径"
    )
    
    parser.add_argument(
        "--video-dir", "-d",
        type=str,
        help="视频文件夹路径（批量处理）"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="输出目录路径"
    )
    
    parser.add_argument(
        "--test", "-t",
        action="store_true",
        help="运行测试模式"
    )
    
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=10,
        help="检索结果数量"
    )
    
    parser.add_argument(
        "--build-index", "-b",
        action="store_true",
        help="构建检索索引"
    )
    
    parser.add_argument(
        "--search", "-s",
        type=str,
        help="执行检索查询"
    )
    
    parser.add_argument(
        "--evaluate-retrieval", "-e",
        action="store_true",
        help="评估检索系统性能"
    )
    
    parser.add_argument(
        "--chat", "-c",
        action="store_true",
        help="启动智能问答模式（集成功能）"
    )
    
    parser.add_argument(
        "--question", "-q",
        type=str,
        help="直接提问（智能问答）"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-72B-Instruct",
        help="指定LLM模型"
    )
    
    parser.add_argument(
        "--index-name",
        type=str,
        default="default",
        help="索引名称"
    )
    
    parser.add_argument(
        "--verbose", "-vv",
        action="store_true",
        help="详细输出模式"
    )
    
    return parser.parse_args()


def process_single_video(video_path: str, output_dir: str = None):
    """处理单个视频文件"""
    pipeline = VideoPreprocessingPipeline()
    
    logger.info(f"开始处理视频: {video_path}")
    
    result = pipeline.process_video(video_path, output_dir)
    
    if result.status == "success":
        print("\n" + "="*60)
        print("视频处理完成!")
        print("="*60)
        print(f"视频文件: {video_path}")
        print(f"视频时长: {result.video_duration:.2f} 秒")
        print(f"处理时间: {result.processing_time:.2f} 秒")
        print(f"处理效率: {(result.processing_time/result.video_duration)*100:.1f}% (目标: <20%)")
        print()
        print("处理结果统计:")
        print(f"  视频分段数量: {len(result.segments)}")
        print(f"  提取关键帧数: {len(result.keyframes)}")
        print(f"  转录语言: {result.transcript_language}")
        print(f"  转录文本长度: {len(result.full_transcript)} 字符")
        print(f"  转录片段数: {len(result.transcript_segments)}")
        print(f"  对齐片段数: {len(result.aligned_segments)}")
        print()
        print("输出文件:")
        print(f"  关键帧目录: {output_dir or get_config().OUTPUT_DIR}/frames/")
        print(f"  转录文件目录: {output_dir or get_config().OUTPUT_DIR}/transcripts/")
        print(f"  元数据目录: {output_dir or get_config().OUTPUT_DIR}/metadata/")
        
        # 显示一些对齐片段的示例
        if result.aligned_segments:
            print()
            print("对齐片段示例 (前3个):")
            for i, seg in enumerate(result.aligned_segments[:3]):
                print(f"  段 {i+1}: {seg['start_time']:.1f}s-{seg['end_time']:.1f}s")
                print(f"       文本: {seg['transcript_text'][:100]}...")
                print(f"       置信度: 视频{seg['video_confidence']:.2f}, 转录{seg['transcript_confidence']:.2f}")
                print()
        
    else:
        print(f"视频处理失败: {result.status}")
        return False


async def start_interactive_chat(index_name: str = "default"):
    """启动交互式聊天模式"""
    print("智能问答系统")
    print("="*60)
    
    # 初始化问答系统
    try:
        qa_pipeline = VideoQAPipeline(index_name)
        advanced_features = AdvancedFeatures(qa_pipeline)
        
        # 检查索引状态
        if not qa_pipeline.retrieval_pipeline.load_existing_index():
            print("检索索引未加载，将仅使用LLM进行问答")
            print()
        else:
            print("检索索引加载成功")
        
        # 启动对话会话
        session_id = qa_pipeline.start_conversation("interactive_user", {
            "mode": "interactive",
            "start_time": time.time()
        })
        
        print(f"会话已启动 (ID: {session_id[:8]}...)")
        print("输入问题开始对话，输入 'quit' 或 'exit' 退出")
        print()
        
        while True:
            try:
                # 获取用户输入
                question = input("用户: ").strip()
                
                if not question:
                    continue
                
                # 退出命令
                if question.lower() in ['quit', 'exit', '退出', '结束']:
                    print("\n感谢使用，再见！")
                    break
                
                # 特殊命令处理
                if question.lower() == 'status':
                    status = qa_pipeline.get_system_status()
                    print("\n系统状态:")
                    print(f"  总查询数: {status['performance']['total_queries']}")
                    print(f"  平均响应时间: {status['performance']['avg_response_time']:.2f}s")
                    print(f"  平均置信度: {status['performance']['avg_confidence']:.3f}")
                    print(f"  缓存命中率: {status['performance']['cache_hit_rate']:.1%}")
                    print(f"  活跃对话数: {status['active_conversations']}")
                    continue
                
                if question.lower() == 'history':
                    analysis = qa_pipeline.get_conversation_analysis(session_id)
                    print("\n 对话质量分析:")
                    print(f"  对话轮次: {analysis.get('total_turns', 0)}")
                    print(f"  质量分数: {analysis.get('quality_score', 0):.3f}")
                    print(f"  平均响应时间: {analysis.get('avg_response_time', 0):.2f}s")
                    continue
                
                # 比较分析
                if question.lower().startswith('compare'):
                    parts = question.split(' ', 1)
                    if len(parts) > 1 and ' vs ' in parts[1]:
                        topics = parts[1].split(' vs ')
                        if len(topics) == 2:
                            print("\n执行比较分析...")
                            response = await advanced_features.comparative_analysis(
                                topics[0].strip(), topics[1].strip(), "interactive_user"
                            )
                            print(f"\n助手: {response.answer}")
                            print(f"   (置信度: {response.confidence_score:.3f}, 用时: {response.response_time:.2f}s)")
                            continue
                
                # 内容总结
                if question.lower().startswith('summarize'):
                    parts = question.split(' ', 1)
                    if len(parts) > 1:
                        topic = parts[1].strip()
                        print("\n生成内容总结...")
                        response = await advanced_features.summarize_video_content(
                            topic, "interactive_user"
                        )
                        print(f"\n助手: {response.answer}")
                        print(f"   (置信度: {response.confidence_score:.3f}, 用时: {response.response_time:.2f}s)")
                        continue
                
                # 普通问答
                print("\n思考中...")
                start_time = time.time()
                
                request = QARequest(
                    question=question,
                    user_id="interactive_user",
                    session_id=session_id,
                    retrieval_k=5,
                    include_sources=True
                )
                
                response = await qa_pipeline.process_question(request)
                
                print(f"\n助手: {response.answer}")
                
                # 显示元信息
                meta_info = []
                meta_info.append(f"置信度: {response.confidence_score:.3f}")
                meta_info.append(f"用时: {response.response_time:.2f}s")
                meta_info.append(f"问题类型: {response.question_type}")
                
                if response.sources:
                    meta_info.append(f"参考来源: {len(response.sources)}个")
                
                if response.cached:
                    meta_info.append("已缓存")
                
                print(f"   ({', '.join(meta_info)})")
                
                # 显示参考来源（如果有）
                if response.sources and len(response.sources) > 0:
                    print("\n参考来源:")
                    for i, source in enumerate(response.sources[:2]):
                        score = source.get('similarity_score', 0)
                        text_preview = source['text'][:80] + "..." if len(source['text']) > 80 else source['text']
                        print(f"   {i+1}. [{score:.3f}] {text_preview}")
                        
                        metadata = source.get('metadata', {})
                        if 'start_time' in metadata:
                            print(f"      时间: {metadata['start_time']:.1f}s - {metadata.get('end_time', 0):.1f}s")
                
                # 质量反馈（如果置信度较低）
                if response.quality_metrics and response.quality_metrics.issues:
                    print("\n 质量提示:")
                    for issue in response.quality_metrics.issues[:2]:
                        print(f"   • {issue}")
                
                print()  # 空行分隔
                
            except KeyboardInterrupt:
                print("\n\n用户中断，退出聊天")
                break
            except Exception as e:
                print(f"\n处理问题时出错: {e}")
                print("请重试或输入 'quit' 退出")
        
        # 结束会话
        qa_pipeline.end_conversation(session_id)
        
        # 显示最终统计
        final_analysis = qa_pipeline.get_conversation_analysis(session_id)
        if final_analysis.get('total_turns', 0) > 0:
            print("\n对话统计:")
            print(f"   总轮次: {final_analysis.get('total_turns', 0)}")
            print(f"  质量分数: {final_analysis.get('quality_score', 0):.3f}")
            print(f"  平均响应时间: {final_analysis.get('avg_response_time', 0):.2f}s")
        
    except Exception as e:
        print(f"初始化智能问答系统失败: {e}")
        return False
    
    return True


async def answer_single_question(question: str, index_name: str = "default", model: str = "gpt-3.5-turbo"):
    """回答单个问题"""
    print(f"处理问题: {question}")
    print("="*60)
    
    try:
        # 初始化问答系统
        qa_pipeline = VideoQAPipeline(index_name)
        
        # 检查索引
        index_loaded = qa_pipeline.retrieval_pipeline.load_existing_index()
        if not index_loaded:
            print(" 检索索引未加载，将仅使用LLM进行问答")
        
        # 处理问题
        request = QARequest(
            question=question,
            user_id="single_query_user",
            preferred_model=model,
            retrieval_k=5,
            include_sources=True
        )
        
        response = await qa_pipeline.process_question(request)
        
        # 显示结果
        print(f"\n回答: {response.answer}")
        print()
        print(f"问题类型: {response.question_type}")
        print(f"置信度: {response.confidence_score:.3f}")
        print(f"响应时间: {response.response_time:.2f}s")
        print(f"使用模型: {response.model_used}")
        
        if response.cached:
            print("结果来源: 缓存")
        
        # 显示参考来源
        if response.sources:
            print(f"\n参考来源 ({len(response.sources)}个):")
            print("-" * 40)
            for i, source in enumerate(response.sources):
                score = source.get('similarity_score', 0)
                print(f"{i+1}. 相似度: {score:.3f}")
                print(f"   文本: {source['text'][:100]}...")
                
                metadata = source.get('metadata', {})
                if 'video_path' in metadata:
                    print(f"   视频: {metadata['video_path']}")
                if 'start_time' in metadata:
                    print(f"   时间: {metadata['start_time']:.1f}s - {metadata.get('end_time', 0):.1f}s")
                print()
        
        # 显示质量评估
        if response.quality_metrics:
            print("质量评估:")
            print(f"  相关性: {response.quality_metrics.relevance_score:.3f}")
            print(f"  准确性: {response.quality_metrics.accuracy_score:.3f}")
            print(f"  完整性: {response.quality_metrics.completeness_score:.3f}")
            print(f"  清晰度: {response.quality_metrics.clarity_score:.3f}")
            
            if response.quality_metrics.issues:
                print("\n改进建议:")
                for suggestion in response.quality_metrics.suggestions[:3]:
                    print(f"  • {suggestion}")
        
        return True
        
    except Exception as e:
        print(f"问答处理失败: {e}")
    
    return True


def process_video_directory(video_dir: str, output_dir: str = None):
    """批量处理视频目录"""
    video_dir = Path(video_dir)
    
    if not video_dir.exists():
        logger.error(f"视频目录不存在: {video_dir}")
        return False
    
    # 查找支持的视频文件
    config = get_config()
    video_files = []
    for ext in config.SUPPORTED_FORMATS:
        video_files.extend(video_dir.glob(f"*{ext}"))
    
    if not video_files:
        logger.error(f"在目录 {video_dir} 中未找到支持的视频文件")
        return False
    
    logger.info(f"找到 {len(video_files)} 个视频文件")
    
    # 批量处理
    pipeline = VideoPreprocessingPipeline()
    results = pipeline.batch_process([str(f) for f in video_files], output_dir)
    
    # 统计结果
    success_count = sum(1 for r in results if r.status == "success")
    
    print("\n" + "="*60)
    print("批量处理完成!")
    print("="*60)
    print(f"总文件数: {len(video_files)}")
    print(f"成功处理: {success_count}")
    print(f"失败处理: {len(video_files) - success_count}")
    print(f"成功率: {success_count/len(video_files)*100:.1f}%")
    
    return success_count > 0


def build_retrieval_index(index_name: str, output_dir: str = None):
    """构建检索索引"""
    print("构建检索索引 ")
    print("="*60)
    
    output_dir = output_dir or str(get_config().OUTPUT_DIR)
    metadata_dir = Path(output_dir) / "metadata"
    
    if not metadata_dir.exists():
        print(" 未找到预处理结果，请先运行视频预处理")
        return False
    
    # 加载预处理结果
    preprocessing_results = []
    for result_file in metadata_dir.glob("*_multimodal_result.json"):
        try:
            with open(result_file, 'r', encoding='utf-8') as f:
                result = json.load(f)
                preprocessing_results.append(result)
        except Exception as e:
            logger.warning(f"加载结果文件失败: {result_file}, 错误: {e}")
    
    if not preprocessing_results:
        print("未找到有效的预处理结果")
        return False
    
    print(f"找到 {len(preprocessing_results)} 个视频的预处理结果")
    
    # 创建检索管道
    retrieval_pipeline = VideoRetrievalPipeline(index_name=index_name)
    
    # 构建索引
    build_result = retrieval_pipeline.build_index_from_preprocessing_results(preprocessing_results)
    
    if build_result.success:
        print("索引构建成功!")
        print("="*60)
        print(f"索引名称: {index_name}")
        print(f"文档数量: {build_result.total_documents}")
        print(f"句子数量: {build_result.sentence_count}")
        print(f"文本块数量: {build_result.chunk_count}")
        print(f"构建时间: {build_result.build_time:.2f} 秒")
        print(f"索引大小: {build_result.index_size_mb:.2f} MB")
        print()
        print("索引文件已保存到 data/vector_stores/ 目录")
        print("现在可以使用 --search 参数进行检索查询")
        
        # 性能评估
        print("\n执行性能评估...")
        perf_stats = retrieval_pipeline.evaluate_performance()
        
        print(f"性能统计:")
        print(f"  平均检索时间: {perf_stats['avg_retrieval_time']:.3f}s")
        print(f"  <100ms查询数: {perf_stats['queries_under_100ms']}/{perf_stats['total_test_queries']}")
        check_mark = '\u2713'
        warning_mark = '\u26a0\ufe0f'
        print(f"  性能目标达成: {check_mark if perf_stats['performance_target_met'] else warning_mark}")
        
        return True
    else:
        print(f"索引构建失败: {build_result.error_message}")
        return False


def evaluate_retrieval_performance(index_name: str):
    """评估检索系统性能"""
    print("评估检索系统性能")
    print("="*60)
    
    # 创建检索管道
    retrieval_pipeline = VideoRetrievalPipeline(index_name=index_name)
    
    # 加载索引
    if not retrieval_pipeline.load_existing_index():
        print(f"索引加载失败: {index_name}")
        print("请先使用 --build-index 构建索引")
        return False
    
    print(f"✓ 索引加载成功: {index_name}")
    
    # 执行性能评估
    try:
        print("\n开始性能评估...")
        perf_stats = retrieval_pipeline.evaluate_performance()
        
        print("\n性能评估结果:")
        print("="*60)
        print(f"测试查询数量: {perf_stats['total_test_queries']}")
        print(f"平均检索时间: {perf_stats['avg_retrieval_time']:.3f}s")
        print(f"最大检索时间: {perf_stats['max_retrieval_time']:.3f}s")
        print(f"<100ms查询数: {perf_stats['queries_under_100ms']}/{perf_stats['total_test_queries']}")
        print(f"快速查询比例: {perf_stats['queries_under_100ms']/perf_stats['total_test_queries']*100:.1f}%")
        
        check_mark = '\u2713'
        warning_mark = '\u26a0\ufe0f'
        print(f"性能目标达成: {check_mark if perf_stats['performance_target_met'] else warning_mark}")
        
        if 'avg_recall_estimate' in perf_stats:
            print(f"平均召回率估计: {perf_stats['avg_recall_estimate']:.3f}")
        
        # 显示系统统计信息
        if 'retrieval_system_stats' in perf_stats:
            system_stats = perf_stats['retrieval_system_stats']
            print(f"\n系统统计:")
            print(f"  索引文档数: {system_stats.total_documents}")
            print(f"  历史查询数: {system_stats.total_queries}")
            print(f"  平均检索时间: {system_stats.avg_retrieval_time:.3f}s")
            print(f"  索引构建时间: {system_stats.index_build_time:.2f}s")
        
        # 性能建议
        print(f"\n性能建议:")
        if perf_stats['avg_retrieval_time'] > 0.1:
            print("  • 检索时间偏高，建议优化索引结构或减少检索维度")
        else:
            print("  • 检索性能良好")
            
        if perf_stats['queries_under_100ms'] / perf_stats['total_test_queries'] < 0.8:
            print("  • 快速查询比例偏低，建议检查索引配置")
        else:
            print("  • 快速查询比例达标")
        
        return True
        
    except Exception as e:
        print(f"性能评估失败: {e}")
        return False


def search_videos(query: str, index_name: str, k: int = 10, strategy: str = "hybrid"):
    """执行视频检索"""
    print(f"执行检索查询: '{query}'")
    print("="*60)
    
    # 创建检索管道
    retrieval_pipeline = VideoRetrievalPipeline(index_name=index_name)
    
    # 加载索引
    if not retrieval_pipeline.load_existing_index():
        print(f"索引加载失败: {index_name}")
        print("请先使用 --build-index 构建索引")
        return False
    
    print(f"✓ 索引加载成功: {index_name}")
    
    # 执行检索
    try:
        result = retrieval_pipeline.search(query, strategy=strategy, k=k)
        
        print(f"\n检索完成!")
        print("="*60)
        print(f"查询: {query}")
        print(f"检索策略: {strategy}")
        print(f"检索时间: {result.retrieval_time:.3f}s")
        print(f"结果数量: {len(result.results)}")
        print(f"候选数量: {result.total_candidates}")
        print()
        
        if result.results:
            print(" 检索结果:")
            print("-" * 60)
            
            for i, res in enumerate(result.results[:5]):  # 显示前5个结果
                # 获取分数
                score = res.get('hybrid_score', res.get('combined_score', res.get('similarity_score', 0)))
                
                print(f"{i+1}. 分数: {score:.3f}")
                print(f"   级别: {res.get('level', 'unknown')}")
                print(f"   文本: {res['text'][:100]}...")
                
                # 显示元数据
                metadata = res.get('metadata', {})
                if 'video_path' in metadata:
                    print(f"   视频: {metadata['video_path']}")
                if 'start_time' in metadata:
                    print(f"   时间: {metadata['start_time']:.1f}s - {metadata.get('end_time', 0):.1f}s")
                
                print()
        
        return True
        
    except Exception as e:
        print(f" 检索失败: {e}")
        return False


def run_test_mode():
    """运行测试模式"""
    print("运行测试模式")
    print("="*60)
    
    try:
        
        print("测试视频预处理")
        from tests.test_preprocessing import main as test_preprocessing
        test_preprocessing()
        
        print("\n" + "="*60)
        
       
        print("测试 智能检索系统")
        from tests.test_retrieval import main as test_retrieval
        test_retrieval()
        
        return True
    except ImportError:
        print(" 测试模块导入失败，请确保测试文件存在")
        return False
    except Exception as e:
        print(f" 测试运行失败: {e}")
        return False


def main():
    """主函数"""
    print(" VideoQA Intelligence System")
    print("基于多模态融合的视频知识问答系统")
    print(" 智能视频预处理与多模态特征提取模块")
    print(" 基于向量数据库的智能检索系统 ")
    print(" 大语言模型集成与智能问答优化")
    print()
    
    args = parse_arguments()
    
    # 设置详细输出
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # 确保目录存在
    ensure_directories()
    
    # 根据参数执行不同操作
    success = False
    
    if args.test:
        success = run_test_mode()
    elif args.video:
        success = process_single_video(args.video, args.output)
    elif args.video_dir:
        success = process_video_directory(args.video_dir, args.output)
    elif args.build_index:
        success = build_retrieval_index(args.index_name, args.output)
    elif args.search:
        # success = search_videos(args.search, args.index_name)
        success = search_videos(args.search, args.index_name, k=args.top_k)
    elif args.evaluate_retrieval:
        success = evaluate_retrieval_performance(args.index_name)
    elif args.chat:
        import asyncio
        success = asyncio.run(start_interactive_chat(args.index_name))
    elif args.question:
        import asyncio
        success = asyncio.run(answer_single_question(args.question, args.index_name, args.model))
    else:
        print("请指定要执行的操作：")
        print("  --video 或 --video-dir: 处理视频")
        print("  --build-index: 构建检索索引")
        print("  --search: 执行检索查询")
        print("  --evaluate-retrieval: 评估检索系统性能")
        print("  --chat: 启动智能问答模式（集成功能）")
        print("  --question: 直接提问（智能问答）")
        print("  --test: 运行测试模式")
        print("使用 --help 查看详细使用说明")
        return
    
    if success:
        print("\n所有操作执行完成!")
    else:
        print("\n操作执行失败!")
        sys.exit(1)


if __name__ == "__main__":
    main()