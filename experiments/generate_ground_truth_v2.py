#!/usr/bin/env python3
"""
Ground Truth Generation Script for Voice-RAG Experiments (v2)

This version cleans PDF headers before chunking.
"""

# Fix for ChromaDB SQLite version requirement
import sys
__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import json
import csv
import logging
import time
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def clean_pdf_text(text: str) -> str:
    """
    Clean PDF text by removing repeated headers/footers.

    Removes patterns like:
    - "Volume 2 of the ELTE Organisational and Operational Regulations"
    - "Academic Regulations for Students"
    - Page numbers on their own lines
    """
    # Remove the ELTE header pattern (with variations in spacing)
    patterns = [
        r'Volume\s+2\s+of\s+the\s+ELTE\s+Organisational\s+and\s+Operational\s+Regulations?\s*\n?',
        r'Academic\s+Regulations\s+for\s+Students\s*\n?',
        r'^\s*\d{1,3}\s*$',  # Standalone page numbers
    ]

    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.MULTILINE | re.IGNORECASE)

    # Clean up excessive whitespace
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # Max 2 newlines
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)  # Normalize spaces
    cleaned = cleaned.strip()

    return cleaned


def load_and_clean_documents(docs_dir: Path) -> List[Document]:
    """Load documents and clean their text content."""
    logger.info(f"Loading documents from: {docs_dir}")

    reader = SimpleDirectoryReader(
        input_dir=str(docs_dir),
        recursive=True,
        required_exts=[".pdf"]
    )

    raw_documents = reader.load_data()
    logger.info(f"Loaded {len(raw_documents)} raw document pages")

    # Clean each document
    cleaned_documents = []
    for doc in raw_documents:
        cleaned_text = clean_pdf_text(doc.text)
        if cleaned_text.strip():  # Only keep non-empty documents
            cleaned_doc = Document(
                text=cleaned_text,
                metadata=doc.metadata
            )
            cleaned_documents.append(cleaned_doc)

    logger.info(f"After cleaning: {len(cleaned_documents)} documents")

    # Show sample of cleaning
    if raw_documents:
        original_len = len(raw_documents[0].text)
        cleaned_len = len(cleaned_documents[0].text) if cleaned_documents else 0
        logger.info(f"Sample: Original {original_len} chars -> Cleaned {cleaned_len} chars")

    return cleaned_documents


def load_qa_dataset(qa_file: Path) -> List[Dict[str, Any]]:
    """Load the QA dataset from JSON file."""
    with open(qa_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def create_ground_truth(
    docs_dir: Path,
    qa_file: Path,
    output_dir: Path,
    top_k: int = 5,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> Path:
    """
    Create ground truth dataset with cleaned PDF text.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load QA dataset
    logger.info(f"Loading QA dataset from: {qa_file}")
    qa_data = load_qa_dataset(qa_file)
    logger.info(f"Loaded {len(qa_data)} questions")

    # Setup embedding model
    logger.info("Loading embedding model...")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device=device
    )
    Settings.embed_model = embed_model
    logger.info(f"Embedding model loaded on {device}")

    # Setup vector store with fresh collection
    vector_store_dir = Path("data/chroma_db_elte_clean")
    vector_store_dir.mkdir(parents=True, exist_ok=True)

    # Delete existing collection if exists
    chroma_client = chromadb.PersistentClient(path=str(vector_store_dir))
    collection_name = "elte_clean"
    try:
        chroma_client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
    except:
        pass

    chroma_collection = chroma_client.create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    logger.info("Vector store initialized")

    # Load and clean documents
    documents = load_and_clean_documents(docs_dir)

    # Create index with text splitter
    text_splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    logger.info("Creating index...")
    index = VectorStoreIndex.from_documents(
        documents,
        vector_store=vector_store,
        transformations=[text_splitter]
    )
    logger.info("Index created")

    # Create retriever
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k
    )

    # Prepare results storage
    results = []
    chunk_registry = {}

    # Run queries
    logger.info(f"Running {len(qa_data)} text queries...")

    for i, qa in enumerate(qa_data):
        question_id = qa['id']
        question_text = qa['question']
        expected_answer = qa['answer']

        logger.info(f"[{i+1}/{len(qa_data)}] Q{question_id}: {question_text[:50]}...")

        try:
            start_time = time.time()
            retrieved_nodes = retriever.retrieve(question_text)
            retrieval_time = time.time() - start_time

            result = {
                'question_id': question_id,
                'question_text': question_text,
                'expected_answer': expected_answer,
                'retrieval_time_ms': round(retrieval_time * 1000, 2),
                'num_chunks_retrieved': len(retrieved_nodes)
            }

            for j, node in enumerate(retrieved_nodes):
                chunk_id = node.node.node_id
                chunk_text = node.node.text
                chunk_score = node.score
                chunk_metadata = node.node.metadata

                if chunk_id not in chunk_registry:
                    chunk_registry[chunk_id] = {
                        'text': chunk_text,
                        'metadata': chunk_metadata
                    }

                result[f'chunk_{j+1}_id'] = chunk_id
                result[f'chunk_{j+1}_score'] = round(chunk_score, 4)
                result[f'chunk_{j+1}_text_preview'] = chunk_text[:300].replace('\n', ' ')

                if 'page_label' in chunk_metadata:
                    result[f'chunk_{j+1}_page'] = chunk_metadata['page_label']

            results.append(result)
            logger.info(f"  -> Retrieved {len(retrieved_nodes)} chunks in {retrieval_time*1000:.1f}ms, top score: {retrieved_nodes[0].score:.3f}")

        except Exception as e:
            logger.error(f"  -> Error: {e}")
            results.append({
                'question_id': question_id,
                'question_text': question_text,
                'expected_answer': expected_answer,
                'error': str(e)
            })

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save main ground truth CSV
    gt_csv_path = output_dir / f"ground_truth_clean_{timestamp}.csv"

    all_columns = ['question_id', 'question_text', 'expected_answer',
                   'retrieval_time_ms', 'num_chunks_retrieved']
    for j in range(top_k):
        all_columns.extend([
            f'chunk_{j+1}_id', f'chunk_{j+1}_score',
            f'chunk_{j+1}_page', f'chunk_{j+1}_text_preview'
        ])
    all_columns.append('error')

    with open(gt_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"Saved: {gt_csv_path}")

    # Save detailed JSON
    gt_json_path = output_dir / f"ground_truth_clean_{timestamp}.json"
    detailed_results = {
        'metadata': {
            'generated_at': timestamp,
            'num_questions': len(qa_data),
            'top_k': top_k,
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'cleaning': 'PDF headers removed'
        },
        'questions': results,
        'chunk_registry': chunk_registry
    }
    with open(gt_json_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {gt_json_path}")

    # Save verification CSV
    verify_csv_path = output_dir / f"verification_clean_{timestamp}.csv"
    with open(verify_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Q_ID', 'Question', 'Expected_Answer',
            'Top_Chunk_Text', 'Score', 'Correct?'
        ])
        for result in results:
            writer.writerow([
                result.get('question_id'),
                result.get('question_text', ''),
                result.get('expected_answer', ''),
                result.get('chunk_1_text_preview', ''),
                result.get('chunk_1_score', ''),
                ''
            ])
    logger.info(f"Saved: {verify_csv_path}")

    # Print summary
    scores = [r.get('chunk_1_score', 0) for r in results if r.get('chunk_1_score')]
    avg_score = sum(scores) / len(scores) if scores else 0

    print("\n" + "="*60)
    print("GROUND TRUTH GENERATION COMPLETE (CLEANED)")
    print("="*60)
    print(f"Questions processed: {len(results)}")
    print(f"Unique chunks: {len(chunk_registry)}")
    print(f"Average top-1 score: {avg_score:.4f}")
    print(f"\nOutput files in: {output_dir}/")
    print(f"  - verification_clean_{timestamp}.csv  <- REVIEW THIS")
    print("="*60)

    return verify_csv_path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--docs-dir', type=Path, default=Path('elte'))
    parser.add_argument('--qa-file', type=Path, default=Path('elte/elte_rag_50_qa.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('experiments/ground_truth'))
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()

    create_ground_truth(
        docs_dir=args.docs_dir,
        qa_file=args.qa_file,
        output_dir=args.output_dir,
        top_k=args.top_k
    )


if __name__ == "__main__":
    main()
