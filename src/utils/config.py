"""Configuration management for the voice-based RAG system."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional


@dataclass
class ModelConfig:
    """Configuration for different models."""
    name: str
    model_id: str
    temperature: float = 0.1
    request_timeout: float = 120.0
    context_window: int = 4096


@dataclass
class ChunkingConfig:
    """Configuration for document chunking."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    separator: str = " "


@dataclass
class RetrievalConfig:
    """Configuration for retrieval parameters."""
    top_k: int = 5
    similarity_cutoff: float = 0.0


@dataclass
class VoiceRAGConfig:
    """Main configuration class for the voice-based RAG system."""
    
    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Whisper ASR model
    whisper_model: str = "medium"
    
    # TTS Configuration
    tts_engine: str = "auto"  # "auto", "edge", "coqui", "piper", "system"
    edge_voice: str = "en-US-AriaNeural"
    coqui_model: str = "tts_models/en/ljspeech/tacotron2-DDC"
    piper_voice: str = "en_US-lessac-medium"
    
    # Paths
    data_dir: Path = Path("data")
    course_materials_dir: Path = Path("data/course_materials")
    test_audio_dir: Path = Path("data/test_audio")
    evaluation_dir: Path = Path("data/evaluation")
    experiments_dir: Path = Path("experiments")
    
    # Vector store
    vector_store_dir: Path = Path("data/chroma_db")
    
    def __post_init__(self):
        """Initialize complex default values."""
        # Model configurations - from smallest to largest
        self.llm_1b = ModelConfig(
            name="qwen_1b",
            model_id="qwen2.5:1.5b-instruct-q4_K_M",
            temperature=0.1,
            request_timeout=60.0
        )
        
        self.llm_3b = ModelConfig(
            name="llama3_3b",
            model_id="llama3.2:3b-instruct-q4_K_M", 
            temperature=0.1,
            request_timeout=90.0
        )
        
        self.llm_8b = ModelConfig(
            name="llama3_8b",
            model_id="llama3:8b-instruct-q4_K_M",
            temperature=0.1,
            request_timeout=120.0
        )
        
        self.llm_70b = ModelConfig(
            name="llama3_70b", 
            model_id="llama3.3:70b-instruct-q4_K_M",
            temperature=0.1,
            request_timeout=300.0
        )
        
        # Chunking configuration
        self.chunking = ChunkingConfig()
        
        # Retrieval configuration
        self.retrieval = RetrievalConfig()
        
        # Convert string paths to Path objects
        for field_name in ["data_dir", "course_materials_dir", "test_audio_dir", 
                          "evaluation_dir", "experiments_dir", "vector_store_dir"]:
            value = getattr(self, field_name)
            if isinstance(value, str):
                setattr(self, field_name, Path(value))
    
    def get_model_config(self, model_size: str) -> ModelConfig:
        """Get model configuration by size."""
        if model_size == "1b":
            return self.llm_1b
        elif model_size == "3b":
            return self.llm_3b
        elif model_size == "8b":
            return self.llm_8b
        elif model_size == "70b":
            return self.llm_70b
        else:
            raise ValueError(f"Unknown model size: {model_size}. Available: 1b, 3b, 8b, 70b")
    
    def create_directories(self):
        """Create all necessary directories."""
        dirs = [
            self.data_dir,
            self.course_materials_dir,
            self.test_audio_dir,
            self.evaluation_dir,
            self.experiments_dir,
            self.vector_store_dir
        ]
        
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)


# Global configuration instance
config = VoiceRAGConfig()


def load_config_from_env() -> VoiceRAGConfig:
    """Load configuration from environment variables."""
    cfg = VoiceRAGConfig()
    
    # Override with environment variables if present
    if whisper_model := os.getenv("WHISPER_MODEL"):
        cfg.whisper_model = whisper_model
    
    if embedding_model := os.getenv("EMBEDDING_MODEL"):
        cfg.embedding_model = embedding_model
    
    if chunk_size := os.getenv("CHUNK_SIZE"):
        cfg.chunking.chunk_size = int(chunk_size)
    
    if chunk_overlap := os.getenv("CHUNK_OVERLAP"):
        cfg.chunking.chunk_overlap = int(chunk_overlap)
    
    if top_k := os.getenv("RETRIEVAL_TOP_K"):
        cfg.retrieval.top_k = int(top_k)
    
    # TTS configuration
    if tts_engine := os.getenv("TTS_ENGINE"):
        cfg.tts_engine = tts_engine
    
    if edge_voice := os.getenv("EDGE_VOICE"):
        cfg.edge_voice = edge_voice
    
    if coqui_model := os.getenv("COQUI_MODEL"):
        cfg.coqui_model = coqui_model
    
    if piper_voice := os.getenv("PIPER_VOICE"):
        cfg.piper_voice = piper_voice
    
    return cfg