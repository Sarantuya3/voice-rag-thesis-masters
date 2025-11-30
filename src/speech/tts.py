"""Text-to-Speech synthesis using Coqui TTS."""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

# Coqui TTS imports - conditional
try:
    from TTS.api import TTS
    COQUI_AVAILABLE = True
except ImportError:
    COQUI_AVAILABLE = False

from ..utils.config import VoiceRAGConfig
from ..evaluation.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class CoquiTTS:
    """Coqui TTS-based Text-to-Speech synthesis."""

    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC", device: str = "auto"):
        """Initialize Coqui TTS.

        Args:
            model_name: Coqui TTS model to use
            device: Device to run on (cpu, cuda, auto)
        """
        self.model_name = model_name

        # Auto-detect device
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except:
                self.device = "cpu"
        else:
            self.device = device

        self.tts = None

        # Check if Coqui TTS is available
        if not COQUI_AVAILABLE:
            logger.warning("Coqui TTS not available. TTS functionality will be limited.")
            return

        self._load_model()

        logger.info(f"Coqui TTS initialized with model: {model_name} on device: {self.device}")
    
    def _load_model(self):
        """Load the Coqui TTS model."""
        if not COQUI_AVAILABLE:
            return
        
        try:
            logger.info(f"Loading Coqui TTS model: {self.model_name}")
            self.tts = TTS(model_name=self.model_name).to(self.device)
            logger.info("Coqui TTS model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Coqui TTS model: {e}")
            self.tts = None
    
    def synthesize_text(self, text: str, output_path: Optional[Union[str, Path]] = None,
                       sample_rate: int = 22050) -> Dict[str, Any]:
        """Synthesize text to speech using Coqui TTS.
        
        Args:
            text: Text to synthesize
            output_path: Optional path to save audio file
            sample_rate: Sample rate for output audio
            
        Returns:
            Dictionary with synthesis results
        """
        if not self.tts:
            return {
                "success": False,
                "error": "Coqui TTS model not available",
                "text": text,
                "synthesis_time": 0.0,
                "audio_path": None
            }
        
        start_time = time.time()
        
        try:
            logger.info(f"Synthesizing text with Coqui TTS: '{text[:50]}...'")
            
            # Generate audio using Coqui TTS
            if output_path:
                audio_path = Path(output_path)
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Coqui TTS can save directly to file
                self.tts.tts_to_file(text=text, file_path=str(audio_path))
                
                synthesis_time = time.time() - start_time
                
                # Get audio duration (approximate based on text length)
                # This is a rough estimation - actual duration would require loading the file
                estimated_duration = len(text.split()) * 0.6  # ~0.6 seconds per word
                
                result = {
                    "success": True,
                    "error": None,
                    "text": text,
                    "text_length": len(text),
                    "word_count": len(text.split()),
                    "synthesis_time": synthesis_time,
                    "audio_path": str(audio_path),
                    "audio_duration": estimated_duration,
                    "model_name": self.model_name,
                    "sample_rate": sample_rate,
                    "engine": "coqui"
                }
                
                logger.info(f"Audio saved to: {audio_path}")
            else:
                # Generate to memory (wav format)
                wav_data = self.tts.tts(text=text)
                
                synthesis_time = time.time() - start_time
                
                result = {
                    "success": True,
                    "error": None,
                    "text": text,
                    "text_length": len(text),
                    "word_count": len(text.split()),
                    "synthesis_time": synthesis_time,
                    "audio_path": None,
                    "audio_data": wav_data,
                    "audio_duration": len(wav_data) / sample_rate if wav_data is not None else 0.0,
                    "model_name": self.model_name,
                    "sample_rate": sample_rate,
                    "engine": "coqui"
                }
            
            logger.info(f"Coqui TTS synthesis completed in {synthesis_time:.3f}s")
            return result
            
        except Exception as e:
            error_msg = f"Coqui TTS synthesis failed: {e}"
            logger.error(error_msg)
            
            return {
                "success": False,
                "error": error_msg,
                "text": text,
                "synthesis_time": time.time() - start_time,
                "audio_path": None
            }
    
    def synthesize_batch(self, texts: List[str], output_dir: Optional[Path] = None,
                        show_progress: bool = True) -> List[Dict[str, Any]]:
        """Synthesize multiple texts to speech using Coqui TTS.
        
        Args:
            texts: List of texts to synthesize
            output_dir: Directory to save audio files (optional)
            show_progress: Whether to show progress
            
        Returns:
            List of synthesis results
        """
        results = []
        total_texts = len(texts)
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting batch Coqui TTS synthesis of {total_texts} texts")
        
        for i, text in enumerate(texts, 1):
            if show_progress:
                logger.info(f"Synthesizing text {i}/{total_texts}: '{text[:30]}...'")
            
            # Determine output path
            output_path = None
            if output_dir:
                output_path = output_dir / f"coqui_tts_{i:03d}.wav"
            
            result = self.synthesize_text(text, output_path)
            result["batch_index"] = i
            results.append(result)
        
        # Calculate batch statistics
        successful = len([r for r in results if r["success"]])
        failed = total_texts - successful
        total_time = sum(r["synthesis_time"] for r in results)
        
        logger.info(f"Batch Coqui TTS synthesis completed: {successful} successful, {failed} failed, total time: {total_time:.3f}s")
        
        return results
    
    def get_available_models(self) -> List[str]:
        """Get list of available Coqui TTS models.
        
        Returns:
            List of available model names
        """
        if not COQUI_AVAILABLE:
            return []
        
        try:
            # Get list of available models from Coqui TTS
            return TTS.list_models()
        except Exception as e:
            logger.warning(f"Could not get Coqui TTS models: {e}")
            return [
                "tts_models/en/ljspeech/tacotron2-DDC",
                "tts_models/en/ljspeech/glow-tts",
                "tts_models/en/ljspeech/speedy-speech",
                "tts_models/en/vctk/vits",
                "tts_models/en/sam/tacotron-DDC"
            ]


class VoiceRAGTTS:
    """Integrated TTS component for the Voice RAG system using Coqui TTS."""

    def __init__(self, config: VoiceRAGConfig, voice_model: Optional[str] = None):
        """Initialize Voice RAG TTS component with Coqui TTS.

        Args:
            config: System configuration
            voice_model: Optional voice model override (Coqui TTS model name)
        """
        self.config = config
        self.metrics_collector: Optional[MetricsCollector] = None

        # Initialize Coqui TTS
        self.coqui_tts = None

        try:
            default_model = voice_model or "tts_models/en/ljspeech/tacotron2-DDC"
            self.coqui_tts = CoquiTTS(model_name=default_model)
            if self.coqui_tts.tts:
                self.tts_engine = "coqui"
                logger.info("Using Coqui TTS engine")
            else:
                self.tts_engine = "none"
                logger.warning("Coqui TTS model not loaded")
        except Exception as e:
            logger.warning(f"Coqui TTS initialization failed: {e}")
            self.tts_engine = "none"
            logger.warning("No TTS engine available")
    
    def synthesize_response(self, response_text: str, query_id: Optional[str] = None,
                          output_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Synthesize RAG response to speech.
        
        Args:
            response_text: Generated response text
            query_id: Optional query identifier for metrics
            output_path: Optional path to save audio file
            
        Returns:
            TTS synthesis result
        """
        if self.tts_engine == "none":
            logger.warning("No TTS engine available - skipping synthesis")
            return {
                "success": False,
                "error": "No TTS engine available",
                "text": response_text,
                "synthesis_time": 0.0,
                "audio_path": None
            }
        
        # Record start time for metrics
        start_time = time.time()
        
        # Prepare text for TTS (clean up if needed)
        clean_text = self._prepare_text_for_tts(response_text)

        # Synthesize using Coqui TTS
        if self.tts_engine == "coqui" and self.coqui_tts:
            result = self.coqui_tts.synthesize_text(clean_text, output_path)
        else:
            result = {
                "success": False,
                "error": "Coqui TTS not available",
                "text": clean_text,
                "synthesis_time": 0.0,
                "audio_path": None
            }
        
        # Record TTS latency in metrics if collector is available
        if self.metrics_collector and query_id:
            self.metrics_collector.record_tts_latency(result["synthesis_time"])
        
        total_time = time.time() - start_time
        result["total_tts_time"] = total_time
        
        logger.info(f"TTS processing completed in {total_time:.3f}s")
        
        return result
    
    def _prepare_text_for_tts(self, text: str) -> str:
        """Prepare text for TTS synthesis.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text suitable for TTS
        """
        # Remove markdown formatting
        import re
        
        # Remove markdown headers
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
        
        # Remove markdown emphasis
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)      # Italic
        text = re.sub(r'`(.*?)`', r'\1', text)        # Code
        
        # Remove URLs
        text = re.sub(r'http[s]?://\S+', '', text)
        
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Limit length for TTS (very long texts can be problematic)
        max_length = 1000
        if len(text) > max_length:
            # Find a good breaking point (end of sentence)
            truncated = text[:max_length]
            last_sentence = truncated.rfind('.')
            if last_sentence > max_length * 0.7:  # If we can find a sentence end in the last 30%
                text = truncated[:last_sentence + 1]
            else:
                text = truncated + "..."
        
        return text
    
    def create_test_audio(self, questions: List[str], output_dir: Path) -> List[Dict[str, Any]]:
        """Create audio files from test questions.
        
        Args:
            questions: List of question texts
            output_dir: Directory to save audio files
            
        Returns:
            List of creation results
        """
        if self.tts_engine == "none":
            logger.error("Cannot create test audio - no TTS engine available")
            return []
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Creating test audio for {len(questions)} questions")
        
        results = []
        
        for i, question in enumerate(questions, 1):
            output_path = output_dir / f"q{i:03d}.wav"

            logger.info(f"Creating audio {i}/{len(questions)}: '{question[:50]}...'")

            if self.tts_engine == "coqui" and self.coqui_tts:
                result = self.coqui_tts.synthesize_text(question, output_path)
            else:
                result = {"success": False, "error": "Coqui TTS not available"}
            
            result["question_id"] = i
            result["question_text"] = question
            results.append(result)
        
        successful = len([r for r in results if r["success"]])
        logger.info(f"Test audio creation completed: {successful}/{len(questions)} successful")
        
        return results
    
    def set_metrics_collector(self, metrics_collector: MetricsCollector):
        """Set metrics collector for TTS component.
        
        Args:
            metrics_collector: MetricsCollector instance
        """
        self.metrics_collector = metrics_collector
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get information about the current TTS engine.

        Returns:
            Dictionary with engine information
        """
        info = {
            "engine": self.tts_engine,
            "available": self.tts_engine != "none"
        }

        if self.tts_engine == "coqui" and self.coqui_tts:
            info["model_name"] = self.coqui_tts.model_name
            info["device"] = self.coqui_tts.device
            info["available_models"] = self.coqui_tts.get_available_models()

        return info


def main():
    """Example usage of TTS components."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Test Coqui TTS functionality")
    parser.add_argument("--text", help="Text to synthesize")
    parser.add_argument("--output", help="Output audio file")
    parser.add_argument("--model", help="Coqui TTS model to use (e.g., tts_models/en/ljspeech/tacotron2-DDC)")
    parser.add_argument("--questions-file", help="JSON file with questions to convert to audio")
    parser.add_argument("--output-dir", help="Output directory for audio files")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Create TTS instance
        config = VoiceRAGConfig()
        tts = VoiceRAGTTS(config, voice_model=args.model)
        
        # Get engine info
        engine_info = tts.get_engine_info()
        print(f"TTS Engine: {json.dumps(engine_info, indent=2)}")
        
        # Synthesize single text
        if args.text:
            result = tts.synthesize_response(args.text, output_path=args.output)
            print(f"Synthesis result: {json.dumps(result, indent=2, default=str)}")
        
        # Convert questions to audio
        if args.questions_file and args.output_dir:
            with open(args.questions_file, 'r') as f:
                questions_data = json.load(f)
            
            questions = [q["question"] for q in questions_data]
            results = tts.create_test_audio(questions, Path(args.output_dir))
            
            successful = len([r for r in results if r["success"]])
            print(f"Created audio for {successful}/{len(questions)} questions")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())