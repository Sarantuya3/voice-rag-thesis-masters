#!/usr/bin/env python3
"""
Complete Voice RAG Pipeline
User -> Whisper ASR -> LlamaIndex Retriever -> Llama 3 LLM -> Coqui TTS -> User
"""

# Fix for ChromaDB SQLite version requirement
import sys
__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import logging
import time
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import sys
import argparse
import json
import tempfile

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.speech.asr import VoiceRAGASR
from src.speech.tts import VoiceRAGTTS
from src.retrieval.rag_pipeline import RAGPipeline
from src.utils.config import VoiceRAGConfig
from src.evaluation.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class VoiceRAGPipeline:
    """Complete Voice RAG system pipeline."""
    
    def __init__(self, config: Optional[VoiceRAGConfig] = None, model_size: str = "8b"):
        """Initialize the complete Voice RAG pipeline.
        
        Args:
            config: System configuration (uses default if None)
            model_size: LLM model size ("8b" or "70b")
        """
        self.config = config or VoiceRAGConfig()
        self.model_size = model_size
        
        # Initialize components
        self.asr = None
        self.rag = None
        self.tts = None
        self.metrics_collector = None
        
        # Pipeline state
        self.is_initialized = False
        self.last_query_id = None
        
        logger.info(f"Voice RAG Pipeline created with {model_size} model")
    
    def initialize(self, documents_dir: Path, force_reindex: bool = False) -> bool:
        """Initialize all pipeline components.
        
        Args:
            documents_dir: Directory containing documents to index
            force_reindex: Whether to force reindexing
            
        Returns:
            True if initialization successful
        """
        try:
            logger.info("Initializing Voice RAG Pipeline components...")
            
            # Initialize metrics collector
            self.metrics_collector = MetricsCollector(self.config.evaluation_dir)
            
            # 1. Initialize ASR (Whisper)
            logger.info("Step 1: Initializing ASR (Whisper)...")
            self.asr = VoiceRAGASR(self.config)
            self.asr.set_metrics_collector(self.metrics_collector)
            logger.info("✅ Whisper ASR initialized")
            
            # 2. Initialize RAG Pipeline (LlamaIndex + LLM)
            logger.info("Step 2: Initializing RAG Pipeline...")
            self.rag = RAGPipeline(self.config, self.model_size)
            self.rag.set_metrics_collector(self.metrics_collector)
            
            # Ingest documents
            logger.info(f"Ingesting documents from: {documents_dir}")
            num_docs = self.rag.ingest_documents(documents_dir, force_reindex)
            logger.info(f"✅ Ingested {num_docs} documents")
            
            # Setup query engine
            self.rag.setup_query_engine()
            logger.info("✅ RAG pipeline initialized")
            
            # 3. Initialize TTS (Coqui/Edge)
            logger.info("Step 3: Initializing TTS...")
            self.tts = VoiceRAGTTS(self.config)
            self.tts.set_metrics_collector(self.metrics_collector)
            logger.info("✅ TTS initialized")
            
            self.is_initialized = True
            logger.info("🎉 Voice RAG Pipeline fully initialized!")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Pipeline initialization failed: {e}")
            return False
    
    def process_voice_query(self, audio_path: Path, output_audio_path: Optional[Path] = None) -> Dict[str, Any]:
        """Process a complete voice query through the pipeline.
        
        Args:
            audio_path: Path to input audio file
            output_audio_path: Optional path for output audio
            
        Returns:
            Complete pipeline results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        query_id = f"voice_query_{int(time.time())}"
        self.last_query_id = query_id
        
        # Start pipeline timing
        pipeline_start = time.time()
        
        logger.info(f"🎤 Processing voice query: {audio_path.name}")
        logger.info("=" * 60)
        
        try:
            # Stage 1: ASR - Convert voice to text
            logger.info("Stage 1: ASR (Voice → Text)")
            asr_start = time.time()
            
            asr_result = self.asr.transcribe_for_rag(audio_path, query_id)
            
            if not asr_result["success"]:
                return {
                    "success": False,
                    "error": f"ASR failed: {asr_result['error']}",
                    "stage": "asr"
                }
            
            query_text = asr_result["cleaned_text"]
            asr_time = time.time() - asr_start
            
            logger.info(f"📝 Transcribed: '{query_text}'")
            logger.info(f"⏱️  ASR time: {asr_time:.3f}s")
            logger.info("")
            
            # Stage 2: RAG - Retrieve and Generate
            logger.info("Stage 2: RAG (Text → Context → LLM Response)")
            rag_start = time.time()
            
            response_text, rag_metadata = self.rag.query(query_text, query_id)
            rag_time = time.time() - rag_start
            
            logger.info(f"🤖 Response: '{response_text[:100]}...'")
            logger.info(f"📄 Retrieved {len(rag_metadata['source_nodes'])} chunks")
            logger.info(f"⏱️  RAG time: {rag_time:.3f}s")
            logger.info("")
            
            # Stage 3: TTS - Convert response to speech
            logger.info("Stage 3: TTS (Text → Voice)")
            tts_start = time.time()
            
            tts_result = self.tts.synthesize_response(
                response_text, 
                query_id, 
                output_audio_path
            )
            
            tts_time = time.time() - tts_start
            
            if tts_result["success"]:
                logger.info("🔊 TTS synthesis completed")
                if output_audio_path:
                    logger.info(f"💾 Audio saved to: {output_audio_path}")
            else:
                logger.warning(f"⚠️  TTS failed: {tts_result['error']}")
            
            logger.info(f"⏱️  TTS time: {tts_time:.3f}s")
            logger.info("")
            
            # Pipeline summary
            total_time = time.time() - pipeline_start
            
            logger.info("🏁 Pipeline Complete!")
            logger.info("=" * 60)
            logger.info(f"📊 Total time: {total_time:.3f}s")
            logger.info(f"   ├── ASR: {asr_time:.3f}s ({asr_time/total_time*100:.1f}%)")
            logger.info(f"   ├── RAG: {rag_time:.3f}s ({rag_time/total_time*100:.1f}%)")
            logger.info(f"   └── TTS: {tts_time:.3f}s ({tts_time/total_time*100:.1f}%)")
            
            # Compile results
            result = {
                "success": True,
                "query_id": query_id,
                "input_audio": str(audio_path),
                "transcribed_text": query_text,
                "response_text": response_text,
                "output_audio": str(output_audio_path) if output_audio_path else None,
                "timing": {
                    "total_time": total_time,
                    "asr_time": asr_time,
                    "rag_time": rag_time,
                    "tts_time": tts_time
                },
                "asr_result": asr_result,
                "rag_metadata": rag_metadata,
                "tts_result": tts_result,
                "retrieved_chunks": len(rag_metadata['source_nodes']),
                "avg_retrieval_score": (
                    sum(rag_metadata['retrieval_scores']) / len(rag_metadata['retrieval_scores'])
                    if rag_metadata['retrieval_scores'] else 0.0
                )
            }
            
            return result
            
        except Exception as e:
            error_msg = f"Pipeline error: {e}"
            logger.error(f"❌ {error_msg}")
            
            return {
                "success": False,
                "error": error_msg,
                "query_id": query_id,
                "timing": {"total_time": time.time() - pipeline_start}
            }
    
    def process_text_query(self, query_text: str, output_audio_path: Optional[Path] = None) -> Dict[str, Any]:
        """Process a text query through RAG + TTS (skip ASR).
        
        Args:
            query_text: Input text query
            output_audio_path: Optional path for output audio
            
        Returns:
            Pipeline results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        query_id = f"text_query_{int(time.time())}"
        self.last_query_id = query_id
        
        pipeline_start = time.time()
        
        logger.info(f"📝 Processing text query: '{query_text}'")
        logger.info("=" * 50)
        
        try:
            # Stage 1: RAG - Retrieve and Generate
            logger.info("Stage 1: RAG (Text → Context → LLM Response)")
            rag_start = time.time()
            
            response_text, rag_metadata = self.rag.query(query_text, query_id)
            rag_time = time.time() - rag_start
            
            logger.info(f"🤖 Response: '{response_text[:100]}...'")
            logger.info(f"📄 Retrieved {len(rag_metadata['source_nodes'])} chunks")
            logger.info(f"⏱️  RAG time: {rag_time:.3f}s")
            
            # Stage 2: TTS - Convert response to speech
            tts_result = {"success": False, "error": "TTS skipped"}
            tts_time = 0.0
            
            if output_audio_path:
                logger.info("Stage 2: TTS (Text → Voice)")
                tts_start = time.time()
                
                tts_result = self.tts.synthesize_response(
                    response_text, 
                    query_id, 
                    output_audio_path
                )
                
                tts_time = time.time() - tts_start
                
                if tts_result["success"]:
                    logger.info("🔊 TTS synthesis completed")
                    logger.info(f"💾 Audio saved to: {output_audio_path}")
                else:
                    logger.warning(f"⚠️  TTS failed: {tts_result['error']}")
                
                logger.info(f"⏱️  TTS time: {tts_time:.3f}s")
            
            total_time = time.time() - pipeline_start
            
            logger.info("🏁 Processing Complete!")
            logger.info(f"📊 Total time: {total_time:.3f}s")
            
            return {
                "success": True,
                "query_id": query_id,
                "query_text": query_text,
                "response_text": response_text,
                "output_audio": str(output_audio_path) if output_audio_path else None,
                "timing": {
                    "total_time": total_time,
                    "rag_time": rag_time,
                    "tts_time": tts_time
                },
                "rag_metadata": rag_metadata,
                "tts_result": tts_result,
                "retrieved_chunks": len(rag_metadata['source_nodes'])
            }
            
        except Exception as e:
            error_msg = f"Pipeline error: {e}"
            logger.error(f"❌ {error_msg}")
            
            return {
                "success": False,
                "error": error_msg,
                "query_id": query_id,
                "timing": {"total_time": time.time() - pipeline_start}
            }
    
    def create_test_queries(self, questions: List[str], output_dir: Path) -> List[str]:
        """Create audio files for test questions.
        
        Args:
            questions: List of question texts
            output_dir: Directory to save audio files
            
        Returns:
            List of created audio file paths
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        logger.info(f"Creating test audio for {len(questions)} questions")
        
        results = self.tts.create_test_audio(questions, output_dir)
        
        # Return list of successful audio files
        audio_files = []
        for result in results:
            if result["success"] and result["audio_path"]:
                audio_files.append(result["audio_path"])
        
        logger.info(f"Created {len(audio_files)} audio files")
        return audio_files
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get status of pipeline components.
        
        Returns:
            Dictionary with component status
        """
        status = {
            "initialized": self.is_initialized,
            "config": {
                "model_size": self.model_size,
                "whisper_model": self.config.whisper_model,
                "embedding_model": self.config.embedding_model
            }
        }
        
        if self.is_initialized:
            # ASR status
            status["asr"] = {
                "available": self.asr is not None,
                "model": self.config.whisper_model
            }
            
            # RAG status  
            if self.rag:
                status["rag"] = self.rag.get_index_stats()
            
            # TTS status
            if self.tts:
                status["tts"] = self.tts.get_engine_info()
        
        return status
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get metrics summary from the last query.
        
        Returns:
            Metrics dictionary
        """
        if not self.metrics_collector:
            return {"error": "No metrics collector available"}
        
        return self.metrics_collector.get_summary()


def demo_pipeline():
    """Demonstrate the voice RAG pipeline with sample data."""
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("🚀 Voice RAG Pipeline Demo")
    logger.info("=" * 50)
    
    # Create pipeline
    pipeline = VoiceRAGPipeline(model_size="8b")  # Can change to "70b" for larger model
    
    # Initialize with sample documents
    docs_dir = Path("data/course_materials")
    
    if not docs_dir.exists():
        logger.error(f"❌ Documents directory not found: {docs_dir}")
        logger.info("💡 Please ensure you have documents in data/course_materials/")
        return False
    
    # Initialize pipeline
    if not pipeline.initialize(docs_dir):
        logger.error("❌ Pipeline initialization failed")
        return False
    
    # Show pipeline status
    status = pipeline.get_pipeline_status()
    logger.info("📊 Pipeline Status:")
    for component, info in status.items():
        if isinstance(info, dict):
            logger.info(f"   {component}: {info}")
        else:
            logger.info(f"   {component}: {info}")
    
    # Test with sample questions
    test_questions = [
        "What is insertion sort?",
        "How does merge sort work?",
        "What are the main types of data structures?"
    ]
    
    logger.info("\n🧪 Testing with sample questions...")
    
    # Create temporary directory for test audio
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Create test audio files
        audio_files = pipeline.create_test_queries(test_questions, temp_path)
        
        if not audio_files:
            logger.warning("⚠️  No audio files created - testing text queries only")
            
            # Test text queries
            for i, question in enumerate(test_questions, 1):
                logger.info(f"\n📝 Test {i}/{len(test_questions)}")
                
                result = pipeline.process_text_query(question)
                
                if result["success"]:
                    logger.info(f"✅ Query processed successfully")
                    logger.info(f"📊 Retrieved {result['retrieved_chunks']} chunks")
                    logger.info(f"⏱️  Total time: {result['timing']['total_time']:.3f}s")
                else:
                    logger.error(f"❌ Query failed: {result['error']}")
        else:
            # Test voice queries
            for i, (audio_file, question) in enumerate(zip(audio_files, test_questions), 1):
                logger.info(f"\n🎤 Voice Test {i}/{len(audio_files)}")
                logger.info(f"Question: {question}")
                
                # Create output audio path
                output_audio = temp_path / f"response_{i}.wav"
                
                result = pipeline.process_voice_query(Path(audio_file), output_audio)
                
                if result["success"]:
                    logger.info(f"✅ Voice query processed successfully")
                    logger.info(f"📊 Retrieved {result['retrieved_chunks']} chunks")
                    logger.info(f"⏱️  Total time: {result['timing']['total_time']:.3f}s")
                else:
                    logger.error(f"❌ Voice query failed: {result['error']}")
    
    logger.info("\n🎉 Demo completed!")
    
    # Show final metrics
    metrics = pipeline.get_metrics_summary()
    if "error" not in metrics:
        logger.info("📈 Final Metrics:")
        for key, value in metrics.items():
            logger.info(f"   {key}: {value}")
    
    return True


def main():
    """Main CLI interface for the Voice RAG Pipeline."""
    parser = argparse.ArgumentParser(description="Voice RAG Pipeline - Complete voice-based question answering system")
    
    # Command selection
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demonstration with sample data")
    
    # Initialize command
    init_parser = subparsers.add_parser("init", help="Initialize pipeline with documents")
    init_parser.add_argument("--docs-dir", required=True, type=Path, help="Directory containing documents")
    init_parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    init_parser.add_argument("--force-reindex", action="store_true", help="Force reindexing")
    
    # Query commands
    voice_parser = subparsers.add_parser("query-voice", help="Process voice query")
    voice_parser.add_argument("--docs-dir", required=True, type=Path, help="Directory containing documents")
    voice_parser.add_argument("--audio", required=True, type=Path, help="Input audio file")
    voice_parser.add_argument("--output-audio", type=Path, help="Output audio file")
    voice_parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    
    text_parser = subparsers.add_parser("query-text", help="Process text query")
    text_parser.add_argument("--docs-dir", required=True, type=Path, help="Directory containing documents")
    text_parser.add_argument("--text", required=True, help="Input text query")
    text_parser.add_argument("--output-audio", type=Path, help="Output audio file")
    text_parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    
    # Status command
    status_parser = subparsers.add_parser("status", help="Show pipeline status")
    status_parser.add_argument("--docs-dir", required=True, type=Path, help="Directory containing documents")
    status_parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        if args.command == "demo":
            success = demo_pipeline()
            return 0 if success else 1
        
        elif args.command == "init":
            pipeline = VoiceRAGPipeline(model_size=args.model_size)
            success = pipeline.initialize(args.docs_dir, args.force_reindex)
            
            if success:
                print("✅ Pipeline initialized successfully")
                return 0
            else:
                print("❌ Pipeline initialization failed")
                return 1
        
        elif args.command == "query-voice":
            pipeline = VoiceRAGPipeline(model_size=args.model_size)
            
            if not pipeline.initialize(args.docs_dir):
                print("❌ Pipeline initialization failed")
                return 1
            
            result = pipeline.process_voice_query(args.audio, args.output_audio)
            
            if result["success"]:
                print("✅ Voice query processed successfully")
                print(f"📝 Transcribed: {result['transcribed_text']}")
                print(f"🤖 Response: {result['response_text']}")
                print(f"⏱️  Total time: {result['timing']['total_time']:.3f}s")
                
                if args.output_audio:
                    print(f"🔊 Audio saved to: {args.output_audio}")
                
                return 0
            else:
                print(f"❌ Voice query failed: {result['error']}")
                return 1
        
        elif args.command == "query-text":
            pipeline = VoiceRAGPipeline(model_size=args.model_size)
            
            if not pipeline.initialize(args.docs_dir):
                print("❌ Pipeline initialization failed")
                return 1
            
            result = pipeline.process_text_query(args.text, args.output_audio)
            
            if result["success"]:
                print("✅ Text query processed successfully")
                print(f"📝 Query: {result['query_text']}")
                print(f"🤖 Response: {result['response_text']}")
                print(f"⏱️  Total time: {result['timing']['total_time']:.3f}s")
                
                if args.output_audio:
                    print(f"🔊 Audio saved to: {args.output_audio}")
                
                return 0
            else:
                print(f"❌ Text query failed: {result['error']}")
                return 1
        
        elif args.command == "status":
            pipeline = VoiceRAGPipeline(model_size=args.model_size)
            pipeline.initialize(args.docs_dir)
            
            status = pipeline.get_pipeline_status()
            print("📊 Pipeline Status:")
            print(json.dumps(status, indent=2, default=str))
            return 0
        
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())