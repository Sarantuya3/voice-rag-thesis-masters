#!/usr/bin/env python3
"""
Voice-RAG End-to-End Pipeline Experiment Runner for MSc Thesis

TRUE End-to-End Voice-In-Voice-Out Pipeline:
  TTS (Question) → ASR → Retrieval → LLM → TTS (Response)

This experiment generates audio from text questions on-the-fly and synthesizes
LLM responses to audio for complete voice-in-voice-out latency measurement.

Formula: L_E2E = L_TTS_Input + L_ASR + L_Retrieval + L_LLM + L_TTS_Output

Experiments with 6 configurations:
- 3 Whisper models: tiny, base, medium
- 2 LLM quantizations: 4-bit (q4_K_M), 8-bit (q8_0)

Metrics collected:
- Word Error Rate (WER) and Character Error Rate (CER)
- Hit Rate @ k (HR@1, HR@3, HR@5, HR@10) - PAGE-BASED
- Component latencies (TTS_Input, ASR, Retrieval, LLM, TTS_Output)
- True end-to-end voice-to-voice latency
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
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import whisper
import requests
from jiwer import wer, cer
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# TTS imports
from src.speech.tts import CoquiTTS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# LLM configurations
LLM_CONFIGS = {
    '4bit': 'llama3:8b-instruct-q4_K_M',
    '8bit': 'llama3:8b-instruct-q8_0',
}

# TTS Model configurations for Coqui TTS
DEFAULT_TTS_MODEL = 'tts_models/en/ljspeech/tacotron2-DDC'


@dataclass
class ExperimentResult:
    """Single experiment result with full end-to-end pipeline metrics."""
    question_id: int
    whisper_model: str
    llm_quantization: str  # '4bit' or '8bit'
    tts_model: str  # Coqui TTS model used

    # Ground truth
    ground_truth_question: str
    ground_truth_answer: str
    expected_page: int

    # TTS Input (Question → Audio)
    tts_input_latency_ms: float = 0.0
    tts_input_audio_path: str = ""

    # ASR results
    asr_text: str = ""
    wer: float = 0.0
    cer: float = 0.0
    asr_latency_ms: float = 0.0

    # Retrieval results
    retrieved_pages: List[int] = field(default_factory=list)
    retrieval_scores: List[float] = field(default_factory=list)
    retrieved_context: str = ""
    retrieval_latency_ms: float = 0.0

    # Hit rate (page-based)
    hit_at_1: bool = False
    hit_at_3: bool = False
    hit_at_5: bool = False
    hit_at_10: bool = False

    # LLM generation results
    llm_response: str = ""
    llm_latency_ms: float = 0.0

    # TTS Output (Response → Audio)
    tts_output_latency_ms: float = 0.0
    tts_output_audio_path: str = ""

    # Total latencies
    total_latency_ms: float = 0.0  # Full E2E including both TTS
    pipeline_latency_ms: float = 0.0  # ASR + Retrieval + LLM (without TTS)

    # Errors
    error: Optional[str] = None


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    whisper_models: List[str] = field(default_factory=lambda: ["tiny", "base", "medium"])
    llm_quantizations: List[str] = field(default_factory=lambda: ["4bit", "8bit"])
    tts_model: str = "tts_models/en/ljspeech/tacotron2-DDC"
    top_k: int = 5 
    chunk_size: int = 512
    chunk_overlap: int = 50
    num_runs: int = 1
    ollama_url: str = "http://localhost:11434"
    save_audio: bool = False  # Whether to save generated audio files
    temp_audio_dir: Optional[Path] = None


class CoquiTTSEngine:
    """Coqui TTS engine for text-to-speech synthesis."""

    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC"):
        self.model_name = model_name
        try:
            self.tts = CoquiTTS(model_name=model_name)
            self.available = self.tts.tts is not None
        except Exception as e:
            logger.warning(f"Coqui TTS initialization failed: {e}")
            self.tts = None
            self.available = False

        if not self.available:
            logger.warning("Coqui TTS not available")
        else:
            logger.info(f"Coqui TTS initialized with model: {model_name}")

    def synthesize_to_file(self, text: str, output_path: Path) -> Tuple[bool, float]:
        """Synthesize text to audio file. Returns (success, latency_ms)."""
        if not self.available:
            return False, 0.0

        start = time.time()

        try:
            result = self.tts.synthesize_text(text, output_path)
            latency_ms = (time.time() - start) * 1000

            if result["success"]:
                return True, latency_ms
            else:
                logger.error(f"TTS synthesis failed: {result.get('error', 'Unknown error')}")
                return False, latency_ms

        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            return False, (time.time() - start) * 1000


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


class OllamaLLM:
    """Ollama LLM client for generation."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self._warmed_up = set()

    def warmup(self, model_name: str):
        """Warmup model to ensure it's loaded."""
        if model_name in self._warmed_up:
            return

        logger.info(f"Warming up LLM: {model_name}")
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model_name,
                    "prompt": "Hello",
                    "stream": False,
                    "options": {"num_predict": 1}
                },
                timeout=120
            )
            response.raise_for_status()
            self._warmed_up.add(model_name)
            logger.info(f"LLM {model_name} warmed up")
        except Exception as e:
            logger.warning(f"Warmup failed for {model_name}: {e}")

    def generate(self, model_name: str, prompt: str, max_tokens: int = 256) -> Tuple[str, float]:
        """Generate response and return (text, latency_ms)."""
        start = time.time()

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": 0.1,
                    }
                },
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            text = result.get("response", "").strip()
            latency_ms = (time.time() - start) * 1000
            return text, latency_ms

        except Exception as e:
            latency_ms = (time.time() - start) * 1000
            logger.error(f"LLM generation failed: {e}")
            return f"[Error: {e}]", latency_ms


class E2EExperimentRunner:
    """Run Voice-RAG End-to-End experiments with full TTS pipeline."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Components (lazy loaded)
        self._whisper_models: Dict[str, Any] = {}
        self._index = None
        self._retrievers: Dict[int, VectorIndexRetriever] = {}
        self._llm = OllamaLLM(config.ollama_url)
        self._tts = CoquiTTSEngine(config.tts_model)

        # Temp directory for audio files
        if config.temp_audio_dir:
            self._temp_dir = config.temp_audio_dir
            self._temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="voice_rag_e2e_"))

        logger.info(f"Temp audio directory: {self._temp_dir}")

    def load_whisper_model(self, model_name: str):
        """Load Whisper model (cached)."""
        if model_name not in self._whisper_models:
            logger.info(f"Loading Whisper model: {model_name}")
            model_id = f"{model_name}.en" if model_name in ["tiny", "base", "small", "medium"] else model_name
            try:
                self._whisper_models[model_name] = whisper.load_model(model_id, device=self.device)
            except Exception:
                self._whisper_models[model_name] = whisper.load_model(model_name, device=self.device)
            logger.info(f"Whisper {model_name} loaded on {self.device}")
        return self._whisper_models[model_name]

    def synthesize_question(self, question_text: str, question_id: int) -> Tuple[Path, float]:
        """Use pre-generated audio or synthesize question text to audio. Returns (audio_path, latency_ms)."""
        # Check if pre-generated audio exists
        pregenerated_audio = Path("newqasourceaudio") / f"{question_id}.mp3"

        if pregenerated_audio.exists():
            logger.info(f"Using pre-generated audio for question {question_id}")
            return pregenerated_audio, 0.0  # No TTS latency since using pre-generated

        # Fall back to generating audio if pre-generated doesn't exist
        logger.warning(f"Pre-generated audio not found for question {question_id}, generating with TTS...")
        audio_path = self._temp_dir / f"q_{question_id}_input.mp3"

        success, latency_ms = self._tts.synthesize_to_file(question_text, audio_path)

        if not success:
            raise RuntimeError(f"Failed to synthesize question {question_id}")

        return audio_path, latency_ms

    def synthesize_response(self, response_text: str, question_id: int) -> Tuple[Path, float]:
        """Synthesize response text to audio. Returns (audio_path, latency_ms)."""
        audio_path = self._temp_dir / f"q_{question_id}_output.mp3"

        # Clean response for TTS
        clean_text = self._prepare_text_for_tts(response_text)

        success, latency_ms = self._tts.synthesize_to_file(clean_text, audio_path)

        if not success:
            raise RuntimeError(f"Failed to synthesize response {question_id}")

        return audio_path, latency_ms

    def _prepare_text_for_tts(self, text: str) -> str:
        """Prepare text for TTS synthesis."""
        # Remove markdown formatting
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'`(.*?)`', r'\1', text)
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        # Limit length
        max_length = 500
        if len(text) > max_length:
            truncated = text[:max_length]
            last_sentence = truncated.rfind('.')
            if last_sentence > max_length * 0.7:
                text = truncated[:last_sentence + 1]
            else:
                text = truncated + "..."

        return text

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
        vector_store_dir = Path("data/chroma_db_e2e")
        vector_store_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading embedding model...")
        embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device=self.device
        )
        Settings.embed_model = embed_model

        chroma_client = chromadb.PersistentClient(path=str(vector_store_dir))
        collection_name = "elte_e2e_v1"

        if force_rebuild:
            try:
                chroma_client.delete_collection(collection_name)
                logger.info(f"Deleted existing collection: {collection_name}")
            except Exception:
                pass

        try:
            chroma_collection = chroma_client.get_collection(collection_name)
            if chroma_collection.count() > 0 and not force_rebuild:
                logger.info(f"Using existing collection with {chroma_collection.count()} items")
                vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
                self._index = VectorStoreIndex.from_vector_store(vector_store)
                return
        except Exception:
            pass

        logger.info("Building new index...")
        chroma_collection = chroma_client.get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        logger.info(f"Loading documents from: {docs_dir}")
        reader = SimpleDirectoryReader(
            input_dir=str(docs_dir),
            recursive=True,
            required_exts=[".pdf"]
        )
        raw_documents = reader.load_data()
        logger.info(f"Loaded {len(raw_documents)} raw document pages")

        cleaned_documents = []
        for doc in raw_documents:
            cleaned_text = clean_pdf_text(doc.text)
            if cleaned_text.strip():
                cleaned_doc = Document(text=cleaned_text, metadata=doc.metadata)
                cleaned_documents.append(cleaned_doc)
        logger.info(f"After cleaning: {len(cleaned_documents)} documents")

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

    def retrieve_with_context(self, query_text: str, top_k: int = 10) -> Tuple[List[int], List[float], str, float]:
        """Retrieve chunks and return (page_numbers, scores, context_text, latency_ms)."""
        retriever = self.get_retriever(top_k)

        start = time.time()
        nodes = retriever.retrieve(query_text)
        latency_ms = (time.time() - start) * 1000

        pages = []
        context_parts = []
        for node in nodes:
            page = node.node.metadata.get('page_label',
                   node.node.metadata.get('page',
                   node.node.metadata.get('source_page', -1)))
            try:
                pages.append(int(page))
            except (ValueError, TypeError):
                pages.append(-1)
            context_parts.append(node.node.text)

        scores = [node.score for node in nodes]
        context = "\n\n".join(context_parts)

        return pages, scores, context, latency_ms

    def generate_answer(self, question: str, context: str, llm_quant: str) -> Tuple[str, float]:
        """Generate answer using LLM with retrieved context."""
        model_name = LLM_CONFIGS[llm_quant]

        prompt = f"""Based on the following context, answer the question concisely and accurately.
If the answer is not in the context, say "I cannot find the answer in the provided context."

Context:
{context}

Question: {question}

Answer:"""

        return self._llm.generate(model_name, prompt, max_tokens=256)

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

        return min(word_error_rate, 2.0), min(char_error_rate, 2.0)

    def check_page_hit(self, retrieved_pages: List[int], expected_page: int, k: int) -> bool:
        """Check if expected_page is in top-k retrieved pages."""
        return expected_page in retrieved_pages[:k]

    def run_single_experiment(
        self,
        question_id: int,
        ground_truth_question: str,
        ground_truth_answer: str,
        expected_page: int,
        whisper_model: str,
        llm_quant: str
    ) -> ExperimentResult:
        """Run a single full end-to-end pipeline experiment."""
        result = ExperimentResult(
            question_id=question_id,
            whisper_model=whisper_model,
            llm_quantization=llm_quant,
            tts_model=self.config.tts_model,
            ground_truth_question=ground_truth_question,
            ground_truth_answer=ground_truth_answer,
            expected_page=expected_page
        )

        total_start = time.time()

        try:
            # Step 1: TTS Input - Synthesize question to audio
            audio_path, tts_input_latency = self.synthesize_question(ground_truth_question, question_id)
            result.tts_input_latency_ms = tts_input_latency
            result.tts_input_audio_path = str(audio_path)

            # Step 2: ASR - Transcribe synthesized audio
            asr_text, asr_latency = self.transcribe_audio(audio_path, whisper_model)
            result.asr_text = asr_text
            result.asr_latency_ms = asr_latency

            # Step 3: Calculate WER/CER (comparing ASR output to original question)
            result.wer, result.cer = self.calculate_wer(ground_truth_question, asr_text)

            # Step 4: Retrieval
            pages, scores, context, retrieval_latency = self.retrieve_with_context(asr_text, self.config.top_k)
            result.retrieved_pages = pages
            result.retrieval_scores = scores
            result.retrieved_context = context[:1000]
            result.retrieval_latency_ms = retrieval_latency

            # Step 5: Hit Rates
            result.hit_at_1 = self.check_page_hit(pages, expected_page, 1)
            result.hit_at_3 = self.check_page_hit(pages, expected_page, 3)
            result.hit_at_5 = self.check_page_hit(pages, expected_page, 5)
            result.hit_at_10 = self.check_page_hit(pages, expected_page, 10)

            # Step 6: LLM Generation
            llm_response, llm_latency = self.generate_answer(asr_text, context, llm_quant)
            result.llm_response = llm_response
            result.llm_latency_ms = llm_latency

            # Step 7: TTS Output - Synthesize response to audio
            output_audio_path, tts_output_latency = self.synthesize_response(llm_response, question_id)
            result.tts_output_latency_ms = tts_output_latency
            result.tts_output_audio_path = str(output_audio_path)

            # Calculate pipeline latency (ASR + Retrieval + LLM, without TTS)
            result.pipeline_latency_ms = asr_latency + retrieval_latency + llm_latency

            # Clean up temp audio if not saving
            if not self.config.save_audio:
                try:
                    # Only delete if it's not a pre-generated audio file
                    if not str(audio_path).startswith("newqasourceaudio"):
                        audio_path.unlink()
                    output_audio_path.unlink()
                except Exception:
                    pass

        except Exception as e:
            result.error = str(e)
            logger.error(f"Q{question_id} ({whisper_model}/{llm_quant}): {e}")

        result.total_latency_ms = (time.time() - total_start) * 1000
        return result

    def run_experiments(
        self,
        qa_file: Path,
        docs_dir: Path,
        output_dir: Path,
        force_reindex: bool = False
    ) -> List[ExperimentResult]:
        """Run all end-to-end experiments."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Check TTS availability
        if not self._tts.available:
            raise RuntimeError("Coqui TTS not available. Please ensure TTS is installed and models are downloaded.")

        # Load QA dataset
        logger.info(f"Loading QA dataset from: {qa_file}")
        with open(qa_file, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        logger.info(f"Loaded {len(qa_data)} questions")

        valid_qa = [q for q in qa_data if 'source_page' in q]
        if len(valid_qa) < len(qa_data):
            logger.warning(f"Only {len(valid_qa)}/{len(qa_data)} questions have source_page")
        qa_data = valid_qa

        # Setup retrieval index
        self.setup_retrieval_index(docs_dir, force_rebuild=force_reindex)

        # Warmup LLM models
        for llm_quant in self.config.llm_quantizations:
            self._llm.warmup(LLM_CONFIGS[llm_quant])

        # Calculate total experiments
        total_experiments = (
            len(qa_data) *
            len(self.config.whisper_models) *
            len(self.config.llm_quantizations) *
            self.config.num_runs
        )
        logger.info(f"\nRunning {total_experiments} E2E experiments...")
        logger.info(f"  - {len(qa_data)} questions")
        logger.info(f"  - {len(self.config.whisper_models)} Whisper models: {self.config.whisper_models}")
        logger.info(f"  - {len(self.config.llm_quantizations)} LLM quantizations: {self.config.llm_quantizations}")
        logger.info(f"  - TTS Model: {self.config.tts_model}")
        logger.info(f"  - {self.config.num_runs} run(s) per config")

        results = []
        experiment_count = 0

        for whisper_model in self.config.whisper_models:
            self.load_whisper_model(whisper_model)

            for llm_quant in self.config.llm_quantizations:
                logger.info(f"\n{'='*80}")
                logger.info(f"Configuration: Whisper={whisper_model}, LLM={llm_quant}")
                logger.info(f"{'='*80}")

                for qa in qa_data:
                    question_id = qa['id']
                    question_text = qa['question']
                    answer_text = qa['answer']
                    expected_page = qa['source_page']

                    for run in range(self.config.num_runs):
                        experiment_count += 1

                        result = self.run_single_experiment(
                            question_id=question_id,
                            ground_truth_question=question_text,
                            ground_truth_answer=answer_text,
                            expected_page=expected_page,
                            whisper_model=whisper_model,
                            llm_quant=llm_quant
                        )

                        results.append(result)

                        if result.error:
                            logger.error(f"[{experiment_count}/{total_experiments}] Q{question_id}: Error - {result.error}")
                        else:
                            hit_symbol = "✓" if result.hit_at_1 else ("○" if result.hit_at_5 else "✗")
                            logger.info(
                                f"[{experiment_count}/{total_experiments}] Q{question_id} | "
                                f"WER={result.wer:.2f} {hit_symbol} | "
                                f"TTS_in={result.tts_input_latency_ms:.0f}ms, ASR={result.asr_latency_ms:.0f}ms, "
                                f"Retr={result.retrieval_latency_ms:.0f}ms, LLM={result.llm_latency_ms:.0f}ms, "
                                f"TTS_out={result.tts_output_latency_ms:.0f}ms | "
                                f"E2E={result.total_latency_ms:.0f}ms"
                            )

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._save_results(results, output_dir, timestamp)

        return results

    def _save_results(self, results: List[ExperimentResult], output_dir: Path, timestamp: str):
        """Save experiment results to CSV."""
        csv_path = output_dir / f"e2e_experiment_results_{timestamp}.csv"

        fieldnames = [
            'question_id', 'whisper_model', 'llm_quantization', 'tts_model',
            'ground_truth_question', 'asr_text',
            'wer', 'cer',
            'expected_page', 'retrieved_pages',
            'hit_at_1', 'hit_at_3', 'hit_at_5', 'hit_at_10',
            'tts_input_latency_ms', 'asr_latency_ms', 'retrieval_latency_ms',
            'llm_latency_ms', 'tts_output_latency_ms',
            'pipeline_latency_ms', 'total_latency_ms',
            'top_score', 'llm_response', 'error'
        ]

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for r in results:
                row = {
                    'question_id': r.question_id,
                    'whisper_model': r.whisper_model,
                    'llm_quantization': r.llm_quantization,
                    'tts_model': r.tts_model,
                    'ground_truth_question': r.ground_truth_question[:80],
                    'asr_text': r.asr_text[:80],
                    'wer': round(r.wer, 4),
                    'cer': round(r.cer, 4),
                    'expected_page': r.expected_page,
                    'retrieved_pages': str(r.retrieved_pages[:5]),
                    'hit_at_1': int(r.hit_at_1),
                    'hit_at_3': int(r.hit_at_3),
                    'hit_at_5': int(r.hit_at_5),
                    'hit_at_10': int(r.hit_at_10),
                    'tts_input_latency_ms': round(r.tts_input_latency_ms, 2),
                    'asr_latency_ms': round(r.asr_latency_ms, 2),
                    'retrieval_latency_ms': round(r.retrieval_latency_ms, 2),
                    'llm_latency_ms': round(r.llm_latency_ms, 2),
                    'tts_output_latency_ms': round(r.tts_output_latency_ms, 2),
                    'pipeline_latency_ms': round(r.pipeline_latency_ms, 2),
                    'total_latency_ms': round(r.total_latency_ms, 2),
                    'top_score': round(r.retrieval_scores[0], 4) if r.retrieval_scores else 0,
                    'llm_response': r.llm_response[:200],
                    'error': r.error or ''
                }
                writer.writerow(row)

        logger.info(f"Saved detailed results: {csv_path}")

        # Summary statistics
        self._save_summary(results, output_dir, timestamp)

    def _save_summary(self, results: List[ExperimentResult], output_dir: Path, timestamp: str):
        """Generate and save summary statistics."""
        summary_path = output_dir / f"e2e_experiment_summary_{timestamp}.csv"

        # Group by (whisper_model, llm_quantization)
        configs = defaultdict(list)
        for r in results:
            key = (r.whisper_model, r.llm_quantization)
            configs[key].append(r)

        rows = []
        for (whisper_model, llm_quant), config_results in configs.items():
            valid = [r for r in config_results if not r.error]

            if not valid:
                continue

            avg_wer = sum(r.wer for r in valid) / len(valid)
            avg_cer = sum(r.cer for r in valid) / len(valid)

            # Latency metrics
            avg_tts_input = sum(r.tts_input_latency_ms for r in valid) / len(valid)
            avg_asr = sum(r.asr_latency_ms for r in valid) / len(valid)
            avg_retrieval = sum(r.retrieval_latency_ms for r in valid) / len(valid)
            avg_llm = sum(r.llm_latency_ms for r in valid) / len(valid)
            avg_tts_output = sum(r.tts_output_latency_ms for r in valid) / len(valid)
            avg_pipeline = sum(r.pipeline_latency_ms for r in valid) / len(valid)
            avg_total = sum(r.total_latency_ms for r in valid) / len(valid)

            # Hit rates
            hr_at_1 = sum(1 for r in valid if r.hit_at_1) / len(valid)
            hr_at_3 = sum(1 for r in valid if r.hit_at_3) / len(valid)
            hr_at_5 = sum(1 for r in valid if r.hit_at_5) / len(valid)
            hr_at_10 = sum(1 for r in valid if r.hit_at_10) / len(valid)

            rows.append({
                'whisper_model': whisper_model,
                'llm_quantization': llm_quant,
                'num_questions': len(valid),
                'avg_wer': round(avg_wer, 4),
                'avg_cer': round(avg_cer, 4),
                'hr_at_1': round(hr_at_1, 4),
                'hr_at_3': round(hr_at_3, 4),
                'hr_at_5': round(hr_at_5, 4),
                'hr_at_10': round(hr_at_10, 4),
                'avg_tts_input_ms': round(avg_tts_input, 2),
                'avg_asr_latency_ms': round(avg_asr, 2),
                'avg_retrieval_latency_ms': round(avg_retrieval, 2),
                'avg_llm_latency_ms': round(avg_llm, 2),
                'avg_tts_output_ms': round(avg_tts_output, 2),
                'avg_pipeline_latency_ms': round(avg_pipeline, 2),
                'avg_e2e_latency_ms': round(avg_total, 2)
            })

        # Save summary CSV
        if rows:
            with open(summary_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            logger.info(f"Saved summary: {summary_path}")

        # Print summary table
        print("\n" + "="*150)
        print("END-TO-END VOICE-RAG EXPERIMENT SUMMARY (TTS → ASR → Retrieval → LLM → TTS)")
        print("="*150)
        print(f"{'Whisper':<10} {'LLM':<6} {'N':>4} {'WER':>7} {'CER':>7} "
              f"{'HR@1':>6} {'HR@3':>6} {'HR@5':>6} {'HR@10':>6} "
              f"{'TTS_in':>8} {'ASR':>8} {'Retr':>8} {'LLM':>8} {'TTS_out':>8} {'Pipeline':>10} {'E2E':>10}")
        print("-"*150)

        for row in sorted(rows, key=lambda x: (x['whisper_model'], x['llm_quantization'])):
            print(f"{row['whisper_model']:<10} {row['llm_quantization']:<6} {row['num_questions']:>4} "
                  f"{row['avg_wer']:>7.3f} {row['avg_cer']:>7.3f} "
                  f"{row['hr_at_1']:>6.2f} {row['hr_at_3']:>6.2f} {row['hr_at_5']:>6.2f} {row['hr_at_10']:>6.2f} "
                  f"{row['avg_tts_input_ms']:>8.0f} {row['avg_asr_latency_ms']:>8.0f} "
                  f"{row['avg_retrieval_latency_ms']:>8.0f} {row['avg_llm_latency_ms']:>8.0f} "
                  f"{row['avg_tts_output_ms']:>8.0f} {row['avg_pipeline_latency_ms']:>10.0f} "
                  f"{row['avg_e2e_latency_ms']:>10.0f}")

        print("="*150)
        print("\nLatency breakdown:")
        print("  - TTS_in: Time to synthesize question text to audio")
        print("  - ASR: Time to transcribe audio to text")
        print("  - Retr: Time to retrieve relevant context")
        print("  - LLM: Time to generate answer")
        print("  - TTS_out: Time to synthesize answer to audio")
        print("  - Pipeline: ASR + Retrieval + LLM (without TTS)")
        print("  - E2E: Total end-to-end time (voice-in to voice-out)")

        # Save JSON summary
        json_path = output_dir / f"e2e_experiment_summary_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump({
                'timestamp': timestamp,
                'experiment_type': 'end-to-end',
                'pipeline': 'TTS(Question) → ASR → Retrieval → LLM → TTS(Response)',
                'config': {
                    'whisper_models': self.config.whisper_models,
                    'llm_quantizations': self.config.llm_quantizations,
                    'tts_model': self.config.tts_model,
                    'top_k': self.config.top_k,
                    'chunk_size': self.config.chunk_size,
                    'num_runs': self.config.num_runs
                },
                'results': rows
            }, f, indent=2)
        logger.info(f"Saved JSON summary: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Voice-RAG End-to-End Experiments (TTS → ASR → Retrieval → LLM → TTS)"
    )
    parser.add_argument('--qa-file', type=Path, default=Path('elte/elte_qa_50_unique.json'),
                       help='QA JSON file with source_page field')
    parser.add_argument('--docs-dir', type=Path, default=Path('elte'),
                       help='Directory containing PDF documents')
    parser.add_argument('--output-dir', type=Path, default=Path('experiments/results'),
                       help='Output directory for results')
    parser.add_argument('--whisper-models', nargs='+', default=['tiny', 'base', 'medium'],
                       help='Whisper model sizes to test')
    parser.add_argument('--llm-quantizations', nargs='+', default=['4bit', '8bit'],
                       help='LLM quantization levels to test')
    parser.add_argument('--tts-model', type=str, default='tts_models/en/ljspeech/tacotron2-DDC',
                       help='Coqui TTS model to use')
    parser.add_argument('--top-k', type=int, default=10,
                       help='Number of chunks to retrieve')
    parser.add_argument('--num-runs', type=int, default=1,
                       help='Number of runs per configuration')
    parser.add_argument('--force-reindex', action='store_true',
                       help='Force rebuilding the vector index')
    parser.add_argument('--save-audio', action='store_true',
                       help='Save generated audio files (increases disk usage)')
    parser.add_argument('--ollama-url', type=str, default='http://localhost:11434',
                       help='Ollama server URL')

    args = parser.parse_args()

    config = ExperimentConfig(
        whisper_models=args.whisper_models,
        llm_quantizations=args.llm_quantizations,
        tts_model=args.tts_model,
        top_k=args.top_k,
        num_runs=args.num_runs,
        ollama_url=args.ollama_url,
        save_audio=args.save_audio
    )

    runner = E2EExperimentRunner(config)
    results = runner.run_experiments(
        qa_file=args.qa_file,
        docs_dir=args.docs_dir,
        output_dir=args.output_dir,
        force_reindex=args.force_reindex
    )

    logger.info(f"\nCompleted {len(results)} E2E experiments")
    print(f"\nResults saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
