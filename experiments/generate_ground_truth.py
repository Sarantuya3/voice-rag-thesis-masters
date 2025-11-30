#!/usr/bin/env python3
"""
Ground Truth Generation Script for Voice-RAG Experiments

This script:
1. Indexes the ELTE PDF into ChromaDB
2. Runs all 50 questions as clean text queries (no ASR)
3. Records retrieved chunk IDs for each question
4. Generates a CSV for manual verification

Output: ground_truth.csv with columns:
- question_id, question_text, expected_answer
- chunk_1_id, chunk_1_text, chunk_1_score
- chunk_2_id, chunk_2_text, chunk_2_score
- ... (top-k chunks)
"""

# Fix for ChromaDB SQLite version requirement
import sys
__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import json
import csv
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import VoiceRAGConfig
from src.retrieval.rag_pipeline import RAGPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_qa_dataset(qa_file: Path) -> List[Dict[str, Any]]:
    """Load the QA dataset from JSON file."""
    with open(qa_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_ground_truth(
    docs_dir: Path,
    qa_file: Path,
    output_dir: Path,
    top_k: int = 5,
    force_reindex: bool = False
) -> Path:
    """
    Create ground truth dataset by running clean text queries.

    Args:
        docs_dir: Directory containing the PDF documents
        qa_file: Path to the QA JSON file
        output_dir: Directory to save outputs
        top_k: Number of chunks to retrieve per query
        force_reindex: Whether to force reindexing

    Returns:
        Path to the generated ground truth CSV
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load QA dataset
    logger.info(f"Loading QA dataset from: {qa_file}")
    qa_data = load_qa_dataset(qa_file)
    logger.info(f"Loaded {len(qa_data)} questions")

    # Initialize RAG pipeline
    logger.info("Initializing RAG pipeline...")
    config = VoiceRAGConfig()
    config.retrieval.top_k = top_k

    # Use a separate collection for ground truth to avoid conflicts
    config.vector_store_dir = Path("data/chroma_db_elte")

    pipeline = RAGPipeline(config, model_size="8b")

    # Index documents
    logger.info(f"Indexing documents from: {docs_dir}")
    num_docs = pipeline.ingest_documents(docs_dir, force_reindex=force_reindex)
    logger.info(f"Indexed {num_docs} documents")

    # Setup query engine
    pipeline.setup_query_engine(similarity_top_k=top_k)

    # Get index stats
    stats = pipeline.get_index_stats()
    logger.info(f"Index stats: {stats}")

    # Prepare results storage
    results = []
    chunk_registry = {}  # Store unique chunks for reference

    # Run queries
    logger.info(f"Running {len(qa_data)} text queries...")

    for i, qa in enumerate(qa_data):
        question_id = qa['id']
        question_text = qa['question']
        expected_answer = qa['answer']

        logger.info(f"[{i+1}/{len(qa_data)}] Q{question_id}: {question_text[:50]}...")

        try:
            # Get retrieval results (without LLM generation)
            start_time = time.time()
            retrieved_nodes = pipeline.get_retriever_results(question_text)
            retrieval_time = time.time() - start_time

            # Build result record
            result = {
                'question_id': question_id,
                'question_text': question_text,
                'expected_answer': expected_answer,
                'retrieval_time_ms': round(retrieval_time * 1000, 2),
                'num_chunks_retrieved': len(retrieved_nodes)
            }

            # Add chunk details
            for j, node in enumerate(retrieved_nodes):
                chunk_id = node.node.node_id
                chunk_text = node.node.text
                chunk_score = node.score
                chunk_metadata = node.node.metadata

                # Store in registry
                if chunk_id not in chunk_registry:
                    chunk_registry[chunk_id] = {
                        'text': chunk_text,
                        'metadata': chunk_metadata
                    }

                result[f'chunk_{j+1}_id'] = chunk_id
                result[f'chunk_{j+1}_score'] = round(chunk_score, 4)
                result[f'chunk_{j+1}_text_preview'] = chunk_text[:300].replace('\n', ' ')

                # Extract page number if available
                if 'page_label' in chunk_metadata:
                    result[f'chunk_{j+1}_page'] = chunk_metadata['page_label']
                elif 'page' in chunk_metadata:
                    result[f'chunk_{j+1}_page'] = chunk_metadata['page']

            results.append(result)
            logger.info(f"  -> Retrieved {len(retrieved_nodes)} chunks in {retrieval_time*1000:.1f}ms")

        except Exception as e:
            logger.error(f"  -> Error: {e}")
            results.append({
                'question_id': question_id,
                'question_text': question_text,
                'expected_answer': expected_answer,
                'error': str(e)
            })

    # Generate timestamp for output files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save main ground truth CSV
    gt_csv_path = output_dir / f"ground_truth_{timestamp}.csv"

    # Determine all column names
    all_columns = ['question_id', 'question_text', 'expected_answer',
                   'retrieval_time_ms', 'num_chunks_retrieved']
    for j in range(top_k):
        all_columns.extend([
            f'chunk_{j+1}_id',
            f'chunk_{j+1}_score',
            f'chunk_{j+1}_page',
            f'chunk_{j+1}_text_preview'
        ])
    all_columns.append('error')

    with open(gt_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    logger.info(f"Saved ground truth CSV: {gt_csv_path}")

    # Save detailed JSON with full chunk texts
    gt_json_path = output_dir / f"ground_truth_{timestamp}.json"
    detailed_results = {
        'metadata': {
            'generated_at': timestamp,
            'num_questions': len(qa_data),
            'top_k': top_k,
            'docs_dir': str(docs_dir),
            'index_stats': stats
        },
        'questions': results,
        'chunk_registry': chunk_registry
    }

    with open(gt_json_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved detailed JSON: {gt_json_path}")

    # Save a simple verification CSV (easier to review)
    verify_csv_path = output_dir / f"verification_{timestamp}.csv"
    with open(verify_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'question_id', 'question', 'expected_answer_preview',
            'top_chunk_preview', 'top_chunk_score', 'is_correct (Y/N)'
        ])

        for result in results:
            writer.writerow([
                result.get('question_id'),
                result.get('question_text', '')[:100],
                result.get('expected_answer', '')[:100],
                result.get('chunk_1_text_preview', '')[:150],
                result.get('chunk_1_score', ''),
                ''  # User fills this
            ])

    logger.info(f"Saved verification CSV: {verify_csv_path}")

    # Print summary
    print("\n" + "="*60)
    print("GROUND TRUTH GENERATION COMPLETE")
    print("="*60)
    print(f"Questions processed: {len(results)}")
    print(f"Unique chunks indexed: {len(chunk_registry)}")
    print(f"\nOutput files:")
    print(f"  1. {gt_csv_path}")
    print(f"  2. {gt_json_path}")
    print(f"  3. {verify_csv_path}")
    print(f"\nNext steps:")
    print(f"  1. Open {verify_csv_path.name}")
    print(f"  2. Review each row and mark 'Y' or 'N' in the last column")
    print(f"  3. Save the file")
    print("="*60)

    return gt_csv_path


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate ground truth for Voice-RAG experiments"
    )
    parser.add_argument(
        '--docs-dir',
        type=Path,
        default=Path('elte'),
        help='Directory containing PDF documents'
    )
    parser.add_argument(
        '--qa-file',
        type=Path,
        default=Path('elte/elte_rag_50_qa.json'),
        help='Path to QA JSON file'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('experiments/ground_truth'),
        help='Output directory for results'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of chunks to retrieve per query'
    )
    parser.add_argument(
        '--force-reindex',
        action='store_true',
        help='Force reindexing of documents'
    )

    args = parser.parse_args()

    try:
        create_ground_truth(
            docs_dir=args.docs_dir,
            qa_file=args.qa_file,
            output_dir=args.output_dir,
            top_k=args.top_k,
            force_reindex=args.force_reindex
        )
    except Exception as e:
        logger.error(f"Failed to generate ground truth: {e}")
        raise


if __name__ == "__main__":
    main()
