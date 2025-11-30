#!/usr/bin/env python3
"""
Voice-RAG Experiment Runner for MSc Thesis (Page-Based Hit Rate)

Experiments:
1. Error Cascade Analysis: ASR WER → RAG Hit Rate
2. Latency Benchmarks: ASR, Retrieval timing
3. Model Comparison: Whisper (tiny/base/medium)

Metrics collected:
- Word Error Rate (WER)
- Character Error Rate (CER)
- Hit Rate @ k (HR@1, HR@3, HR@5) - PAGE-BASED
- Component latencies (ASR, Retrieval)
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
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import whisper
from jiwer import wer, cer
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    """Single experiment result with page-based evaluation."""
    question_id: int
    whisper_model: str

    # Ground truth
    ground_truth_question: str
    ground_truth_answer: str
    expected_page: int  # Source page from QA JSON

    # ASR results
    asr_text: str
    wer: float
    cer: float
    asr_latency_ms: float

    # Retrieval results (page-based)
    retrieved_pages: List[int] = field(default_factory=list)
    retrieval_scores: List[float] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0

    # Hit rate (page-based)
    hit_at_1: bool = False
    hit_at_3: bool = False
    hit_at_5: bool = False

    # Errors
    error: Optional[str] = None


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    whisper_models: List[str] = field(default_factory=lambda: ["tiny", "base", "medium"])
    top_k: int = 5
    chunk_size: int = 512
    chunk_overlap: int = 50
    num_runs: int = 1  # For variance measurement


def clean_pdf_text(text: str) -> str:
    """Clean PDF text by removing repeated headers/footers."""
    patterns = [
        r'Volume\s+2\s+of\s+the\s+ELTE\s+Organisational\s+and\s+Operational\s+Regulations?\s*\n?',
        r'Academic\s+Regulations\s+for\s+Students\s*\n?',
        r'^\s*\d{1,3}\s*$',
    ]
    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    return cleaned.strip()


class ExperimentRunner:
    """Run Voice-RAG experiments with page-based Hit Rate."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Components (lazy loaded)
        self._whisper_models: Dict[str, Any] = {}
        self._index = None
        self._retrievers: Dict[int, VectorIndexRetriever] = {}

    def load_whisper_model(self, model_name: str):
        """Load Whisper model (cached)."""
        if model_name not in self._whisper_models:
            logger.info(f"Loading Whisper model: {model_name}")
            # Use English-only models for faster processing
            model_id = f"{model_name}.en" if model_name in ["tiny", "base", "small", "medium"] else model_name
            try:
                self._whisper_models[model_name] = whisper.load_model(model_id, device=self.device)
            except Exception:
                # Fallback to multilingual if English-only not available
                self._whisper_models[model_name] = whisper.load_model(model_name, device=self.device)
            logger.info(f"Whisper {model_name} loaded on {self.device}")
        return self._whisper_models[model_name]

    def transcribe_audio(self, audio_path: Path, model_name: str) -> Tuple[str, float]:
        """Transcribe audio file and return (text, latency_ms)."""
        model = self.load_whisper_model(model_name)

        start = time.time()
        result = model.transcribe(str(audio_path))
        latency_ms = (time.time() - start) * 1000

        text = result["text"].strip()
        return text, latency_ms

    def setup_retrieval_index(self, docs_dir: Path, force_rebuild: bool = False):
        """Build or load the retrieval index."""
        vector_store_dir = Path("data/chroma_db_experiments")
        vector_store_dir.mkdir(parents=True, exist_ok=True)

        # Setup embedding model
        logger.info("Loading embedding model...")
        embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device=self.device
        )
        Settings.embed_model = embed_model

        # Setup vector store
        chroma_client = chromadb.PersistentClient(path=str(vector_store_dir))
        collection_name = "elte_experiments_v2"

        if force_rebuild:
            try:
                chroma_client.delete_collection(collection_name)
                logger.info(f"Deleted existing collection: {collection_name}")
            except Exception:
                pass

        # Check if collection exists
        try:
            chroma_collection = chroma_client.get_collection(collection_name)
            if chroma_collection.count() > 0 and not force_rebuild:
                logger.info(f"Using existing collection with {chroma_collection.count()} items")
                vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
                self._index = VectorStoreIndex.from_vector_store(vector_store)
                return
        except Exception:
            pass

        # Build new index
        logger.info("Building new index...")
        chroma_collection = chroma_client.get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        # Load and clean documents
        logger.info(f"Loading documents from: {docs_dir}")
        reader = SimpleDirectoryReader(
            input_dir=str(docs_dir),
            recursive=True,
            required_exts=[".pdf"]
        )
        raw_documents = reader.load_data()
        logger.info(f"Loaded {len(raw_documents)} raw document pages")

        # Clean documents (preserve page metadata)
        cleaned_documents = []
        for doc in raw_documents:
            cleaned_text = clean_pdf_text(doc.text)
            if cleaned_text.strip():
                cleaned_doc = Document(text=cleaned_text, metadata=doc.metadata)
                cleaned_documents.append(cleaned_doc)
        logger.info(f"After cleaning: {len(cleaned_documents)} documents")

        # Create index
        text_splitter = SentenceSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )

        self._index = VectorStoreIndex.from_documents(
            cleaned_documents,
            vector_store=vector_store,
            transformations=[text_splitter]
        )
        logger.info("Index created")

    def get_retriever(self, top_k: int) -> VectorIndexRetriever:
        """Get or create retriever for given top_k."""
        if top_k not in self._retrievers:
            self._retrievers[top_k] = VectorIndexRetriever(
                index=self._index,
                similarity_top_k=top_k
            )
        return self._retrievers[top_k]

    def retrieve_with_pages(self, query_text: str, top_k: int = 5) -> Tuple[List[int], List[float], float]:
        """Retrieve chunks and return (page_numbers, scores, latency_ms)."""
        retriever = self.get_retriever(top_k)

        start = time.time()
        nodes = retriever.retrieve(query_text)
        latency_ms = (time.time() - start) * 1000

        # Extract page numbers from chunk metadata
        pages = []
        for node in nodes:
            # Try different metadata keys for page number
            page = node.node.metadata.get('page_label',
                   node.node.metadata.get('page',
                   node.node.metadata.get('source_page', -1)))
            try:
                pages.append(int(page))
            except (ValueError, TypeError):
                pages.append(-1)

        scores = [node.score for node in nodes]

        return pages, scores, latency_ms

    def calculate_wer(self, reference: str, hypothesis: str) -> Tuple[float, float]:
        """Calculate WER and CER between reference and hypothesis."""
        ref = reference.lower().strip()
        hyp = hypothesis.lower().strip()

        if not ref or not hyp:
            return 1.0, 1.0

        try:
            word_error_rate = wer(ref, hyp)
            char_error_rate = cer(ref, hyp)
        except Exception:
            word_error_rate = 1.0
            char_error_rate = 1.0

        return min(word_error_rate, 2.0), min(char_error_rate, 2.0)  # Cap at 200%

    def check_page_hit(self, retrieved_pages: List[int], expected_page: int, k: int) -> bool:
        """Check if expected_page is in top-k retrieved pages."""
        return expected_page in retrieved_pages[:k]

    def run_single_experiment(
        self,
        question_id: int,
        audio_path: Path,
        ground_truth_question: str,
        ground_truth_answer: str,
        expected_page: int,
        whisper_model: str
    ) -> ExperimentResult:
        """Run a single experiment with page-based evaluation."""
        result = ExperimentResult(
            question_id=question_id,
            whisper_model=whisper_model,
            ground_truth_question=ground_truth_question,
            ground_truth_answer=ground_truth_answer,
            expected_page=expected_page,
            asr_text="",
            wer=0.0,
            cer=0.0,
            asr_latency_ms=0.0
        )

        try:
            # Step 1: ASR - Transcribe audio
            asr_text, asr_latency = self.transcribe_audio(audio_path, whisper_model)
            result.asr_text = asr_text
            result.asr_latency_ms = asr_latency

            # Step 2: Calculate WER/CER (compare ASR output to ground truth question)
            result.wer, result.cer = self.calculate_wer(ground_truth_question, asr_text)

            # Step 3: Retrieval using ASR output
            pages, scores, retrieval_latency = self.retrieve_with_pages(asr_text, self.config.top_k)
            result.retrieved_pages = pages
            result.retrieval_scores = scores
            result.retrieval_latency_ms = retrieval_latency

            # Step 4: Calculate Page-Based Hit Rates
            result.hit_at_1 = self.check_page_hit(pages, expected_page, 1)
            result.hit_at_3 = self.check_page_hit(pages, expected_page, 3)
            result.hit_at_5 = self.check_page_hit(pages, expected_page, 5)

        except Exception as e:
            result.error = str(e)
            logger.error(f"Q{question_id} ({whisper_model}): {e}")

        return result

    def run_experiments(
        self,
        qa_file: Path,
        audio_dir: Path,
        docs_dir: Path,
        output_dir: Path,
        force_reindex: bool = False
    ) -> List[ExperimentResult]:
        """Run all experiments."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load QA dataset (contains question, answer, source_page)
        logger.info(f"Loading QA dataset from: {qa_file}")
        with open(qa_file, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        logger.info(f"Loaded {len(qa_data)} questions")

        # Verify all questions have source_page
        valid_qa = [q for q in qa_data if 'source_page' in q]
        if len(valid_qa) < len(qa_data):
            logger.warning(f"Only {len(valid_qa)}/{len(qa_data)} questions have source_page")
        qa_data = valid_qa

        # Setup retrieval index
        self.setup_retrieval_index(docs_dir, force_rebuild=force_reindex)

        # Calculate total experiments
        total_experiments = len(qa_data) * len(self.config.whisper_models) * self.config.num_runs
        logger.info(f"Running {total_experiments} experiments...")
        logger.info(f"  - {len(qa_data)} questions")
        logger.info(f"  - {len(self.config.whisper_models)} Whisper models: {self.config.whisper_models}")
        logger.info(f"  - {self.config.num_runs} run(s) per config")

        results = []
        experiment_count = 0

        for whisper_model in self.config.whisper_models:
            # Pre-load whisper model for this batch
            self.load_whisper_model(whisper_model)

            logger.info(f"\n{'='*60}")
            logger.info(f"Whisper Model: {whisper_model}")
            logger.info(f"{'='*60}")

            for qa in qa_data:
                question_id = qa['id']
                question_text = qa['question']
                answer_text = qa['answer']
                expected_page = qa['source_page']

                # Get audio file
                audio_path = audio_dir / f"{question_id}.mp3"
                if not audio_path.exists():
                    # Try .wav extension
                    audio_path = audio_dir / f"{question_id}.wav"
                    if not audio_path.exists():
                        logger.warning(f"Audio not found for Q{question_id}")
                        continue

                for run in range(self.config.num_runs):
                    experiment_count += 1

                    result = self.run_single_experiment(
                        question_id=question_id,
                        audio_path=audio_path,
                        ground_truth_question=question_text,
                        ground_truth_answer=answer_text,
                        expected_page=expected_page,
                        whisper_model=whisper_model
                    )

                    results.append(result)

                    # Log progress
                    if result.error:
                        logger.error(f"[{experiment_count}/{total_experiments}] Q{question_id}: Error - {result.error}")
                    else:
                        hit_symbol = "✓" if result.hit_at_1 else ("○" if result.hit_at_5 else "✗")
                        logger.info(
                            f"[{experiment_count}/{total_experiments}] Q{question_id} | "
                            f"WER={result.wer:.2f} | "
                            f"Page {expected_page}→{result.retrieved_pages[:3]} {hit_symbol} | "
                            f"ASR={result.asr_latency_ms:.0f}ms"
                        )

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._save_results(results, output_dir, timestamp)

        return results

    def _save_results(self, results: List[ExperimentResult], output_dir: Path, timestamp: str):
        """Save experiment results to CSV."""
        # Detailed CSV
        csv_path = output_dir / f"experiment_results_{timestamp}.csv"

        fieldnames = [
            'question_id', 'whisper_model',
            'ground_truth_question', 'asr_text',
            'wer', 'cer',
            'expected_page', 'retrieved_pages',
            'hit_at_1', 'hit_at_3', 'hit_at_5',
            'asr_latency_ms', 'retrieval_latency_ms',
            'top_score', 'error'
        ]

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for r in results:
                row = {
                    'question_id': r.question_id,
                    'whisper_model': r.whisper_model,
                    'ground_truth_question': r.ground_truth_question[:80],
                    'asr_text': r.asr_text[:80],
                    'wer': round(r.wer, 4),
                    'cer': round(r.cer, 4),
                    'expected_page': r.expected_page,
                    'retrieved_pages': str(r.retrieved_pages[:5]),
                    'hit_at_1': int(r.hit_at_1),
                    'hit_at_3': int(r.hit_at_3),
                    'hit_at_5': int(r.hit_at_5),
                    'asr_latency_ms': round(r.asr_latency_ms, 2),
                    'retrieval_latency_ms': round(r.retrieval_latency_ms, 2),
                    'top_score': round(r.retrieval_scores[0], 4) if r.retrieval_scores else 0,
                    'error': r.error or ''
                }
                writer.writerow(row)

        logger.info(f"Saved detailed results: {csv_path}")

        # Summary statistics
        self._save_summary(results, output_dir, timestamp)

    def _save_summary(self, results: List[ExperimentResult], output_dir: Path, timestamp: str):
        """Generate and save summary statistics."""
        summary_path = output_dir / f"experiment_summary_{timestamp}.csv"

        # Group by whisper model
        configs = defaultdict(list)
        for r in results:
            configs[r.whisper_model].append(r)

        rows = []
        for whisper_model, config_results in configs.items():
            # Filter valid results (no errors)
            valid = [r for r in config_results if not r.error]

            if not valid:
                continue

            # Calculate metrics
            avg_wer = sum(r.wer for r in valid) / len(valid)
            avg_cer = sum(r.cer for r in valid) / len(valid)
            avg_asr_latency = sum(r.asr_latency_ms for r in valid) / len(valid)
            avg_retrieval_latency = sum(r.retrieval_latency_ms for r in valid) / len(valid)

            hr_at_1 = sum(1 for r in valid if r.hit_at_1) / len(valid)
            hr_at_3 = sum(1 for r in valid if r.hit_at_3) / len(valid)
            hr_at_5 = sum(1 for r in valid if r.hit_at_5) / len(valid)

            rows.append({
                'whisper_model': whisper_model,
                'num_questions': len(valid),
                'avg_wer': round(avg_wer, 4),
                'avg_cer': round(avg_cer, 4),
                'hr_at_1': round(hr_at_1, 4),
                'hr_at_3': round(hr_at_3, 4),
                'hr_at_5': round(hr_at_5, 4),
                'avg_asr_latency_ms': round(avg_asr_latency, 2),
                'avg_retrieval_latency_ms': round(avg_retrieval_latency, 2),
                'total_latency_ms': round(avg_asr_latency + avg_retrieval_latency, 2)
            })

        # Save summary
        if rows:
            with open(summary_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            logger.info(f"Saved summary: {summary_path}")

        # Print summary table
        print("\n" + "="*90)
        print("EXPERIMENT SUMMARY (Page-Based Hit Rate)")
        print("="*90)
        print(f"{'Whisper':<10} {'N':>4} {'WER':>8} {'CER':>8} {'HR@1':>8} {'HR@3':>8} {'HR@5':>8} {'ASR(ms)':>10} {'Retr(ms)':>10}")
        print("-"*90)

        for row in sorted(rows, key=lambda x: x['whisper_model']):
            print(f"{row['whisper_model']:<10} {row['num_questions']:>4} "
                  f"{row['avg_wer']:>8.3f} {row['avg_cer']:>8.3f} "
                  f"{row['hr_at_1']:>8.3f} {row['hr_at_3']:>8.3f} {row['hr_at_5']:>8.3f} "
                  f"{row['avg_asr_latency_ms']:>10.1f} {row['avg_retrieval_latency_ms']:>10.1f}")

        print("="*90)

        # Save JSON summary for plotting
        json_path = output_dir / f"experiment_summary_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump({
                'timestamp': timestamp,
                'config': {
                    'whisper_models': self.config.whisper_models,
                    'top_k': self.config.top_k,
                    'chunk_size': self.config.chunk_size,
                    'num_runs': self.config.num_runs
                },
                'results': rows
            }, f, indent=2)
        logger.info(f"Saved JSON summary: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Voice-RAG experiments (Page-Based Hit Rate)")
    parser.add_argument('--qa-file', type=Path, default=Path('elte/elte_qa_50_unique.json'),
                       help='QA JSON file with source_page field')
    parser.add_argument('--audio-dir', type=Path, default=Path('elte/audio'),
                       help='Directory containing audio files (1.mp3, 2.mp3, ...)')
    parser.add_argument('--docs-dir', type=Path, default=Path('elte'),
                       help='Directory containing PDF documents')
    parser.add_argument('--output-dir', type=Path, default=Path('experiments/results'),
                       help='Output directory for results')
    parser.add_argument('--whisper-models', nargs='+', default=['tiny', 'base', 'medium'],
                       help='Whisper model sizes to test')
    parser.add_argument('--top-k', type=int, default=5,
                       help='Number of chunks to retrieve')
    parser.add_argument('--num-runs', type=int, default=1,
                       help='Number of runs per configuration')
    parser.add_argument('--force-reindex', action='store_true',
                       help='Force rebuilding the vector index')

    args = parser.parse_args()

    # Create config
    config = ExperimentConfig(
        whisper_models=args.whisper_models,
        top_k=args.top_k,
        num_runs=args.num_runs
    )

    # Run experiments
    runner = ExperimentRunner(config)
    results = runner.run_experiments(
        qa_file=args.qa_file,
        audio_dir=args.audio_dir,
        docs_dir=args.docs_dir,
        output_dir=args.output_dir,
        force_reindex=args.force_reindex
    )

    logger.info(f"\nCompleted {len(results)} experiments")
    print(f"\nResults saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
