"""Automatic Speech Recognition using OpenAI Whisper."""

import logging
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import tempfile
import os

# Whisper import - conditional
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

# Audio processing
try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from ..utils.config import VoiceRAGConfig
from ..evaluation.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class WhisperASR:
    """Whisper-based Automatic Speech Recognition."""

    def __init__(self, model_name: str = "medium", device: Optional[str] = None):
        """Initialize Whisper ASR.

        Args:
            model_name: Whisper model size (tiny, base, small, medium, large)
            device: Device to run model on (cpu, cuda, None for auto-detect)
        """
        if not WHISPER_AVAILABLE:
            raise ImportError("Whisper is not available. Install with: pip install openai-whisper")

        self.model_name = model_name

        # Auto-detect device if not specified
        if device is None:
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except:
                self.device = "cpu"
        else:
            self.device = device

        self.model = None

        # Load model
        self._load_model()

        logger.info(f"Whisper ASR initialized with model: {model_name} on device: {self.device}")
    
    def _load_model(self):
        """Load the Whisper model."""
        try:
            logger.info(f"Loading Whisper model: {self.model_name}")
            self.model = whisper.load_model(self.model_name, device=self.device)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def transcribe_file(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with transcription results
        """
        if not self.model:
            raise RuntimeError("Whisper model not loaded")
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Transcribing audio file: {audio_path.name}")
        
        start_time = time.time()
        
        try:
            # Transcribe using Whisper
            result = self.model.transcribe(str(audio_path))
            
            transcription_time = time.time() - start_time
            
            # Extract relevant information
            transcription_result = {
                "text": result["text"].strip(),
                "language": result.get("language", "unknown"),
                "segments": result.get("segments", []),
                "transcription_time": transcription_time,
                "audio_file": str(audio_path),
                "model_name": self.model_name,
                "success": True,
                "error": None
            }
            
            # Add segment-level information
            if transcription_result["segments"]:
                transcription_result["word_count"] = len(transcription_result["text"].split())
                transcription_result["duration"] = max(seg["end"] for seg in transcription_result["segments"])
                transcription_result["confidence_scores"] = [
                    seg.get("no_speech_prob", 0.0) for seg in transcription_result["segments"]
                ]
                transcription_result["avg_confidence"] = (
                    1.0 - sum(transcription_result["confidence_scores"]) / len(transcription_result["confidence_scores"])
                    if transcription_result["confidence_scores"] else 0.0
                )
            
            logger.info(f"Transcription completed in {transcription_time:.3f}s: '{transcription_result['text'][:100]}...'")
            
            return transcription_result
            
        except Exception as e:
            error_msg = f"Transcription failed: {e}"
            logger.error(error_msg)
            
            return {
                "text": "",
                "language": "unknown",
                "segments": [],
                "transcription_time": time.time() - start_time,
                "audio_file": str(audio_path),
                "model_name": self.model_name,
                "success": False,
                "error": error_msg
            }
    
    def transcribe_batch(self, audio_files: List[Union[str, Path]], 
                        show_progress: bool = True) -> List[Dict[str, Any]]:
        """Transcribe multiple audio files.
        
        Args:
            audio_files: List of audio file paths
            show_progress: Whether to show progress
            
        Returns:
            List of transcription results
        """
        results = []
        total_files = len(audio_files)
        
        logger.info(f"Starting batch transcription of {total_files} files")
        
        for i, audio_path in enumerate(audio_files, 1):
            if show_progress:
                logger.info(f"Transcribing file {i}/{total_files}: {Path(audio_path).name}")
            
            result = self.transcribe_file(audio_path)
            results.append(result)
        
        # Calculate batch statistics
        successful = len([r for r in results if r["success"]])
        failed = total_files - successful
        total_time = sum(r["transcription_time"] for r in results)
        
        logger.info(f"Batch transcription completed: {successful} successful, {failed} failed, total time: {total_time:.3f}s")
        
        return results
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported audio formats.
        
        Returns:
            List of supported file extensions
        """
        # Whisper supports most common audio formats
        return [".wav", ".mp3", ".mp4", ".m4a", ".flac", ".aac", ".ogg", ".wma"]
    
    def validate_audio_file(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """Validate audio file format and properties.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with validation results
        """
        audio_path = Path(audio_path)
        
        validation = {
            "file_exists": audio_path.exists(),
            "file_size": 0,
            "format_supported": False,
            "duration": None,
            "sample_rate": None,
            "channels": None,
            "valid": False,
            "error": None
        }
        
        if not validation["file_exists"]:
            validation["error"] = f"File does not exist: {audio_path}"
            return validation
        
        try:
            # Check file size
            validation["file_size"] = audio_path.stat().st_size
            
            # Check format
            file_ext = audio_path.suffix.lower()
            validation["format_supported"] = file_ext in self.get_supported_formats()
            
            if not validation["format_supported"]:
                validation["error"] = f"Unsupported format: {file_ext}"
                return validation
            
            # Try to get audio properties using soundfile if available
            if SOUNDFILE_AVAILABLE:
                try:
                    with sf.SoundFile(audio_path) as f:
                        validation["duration"] = len(f) / f.samplerate
                        validation["sample_rate"] = f.samplerate
                        validation["channels"] = f.channels
                except Exception as e:
                    logger.warning(f"Could not read audio properties with soundfile: {e}")
            
            # For WAV files, try using wave module
            elif file_ext == ".wav":
                try:
                    with wave.open(str(audio_path), 'rb') as w:
                        frames = w.getnframes()
                        sample_rate = w.getframerate()
                        validation["duration"] = frames / sample_rate
                        validation["sample_rate"] = sample_rate
                        validation["channels"] = w.getnchannels()
                except Exception as e:
                    logger.warning(f"Could not read WAV properties: {e}")
            
            validation["valid"] = True
            
        except Exception as e:
            validation["error"] = str(e)
        
        return validation


class AudioProcessor:
    """Utility class for audio file processing and conversion."""
    
    def __init__(self):
        """Initialize audio processor."""
        self.temp_dir = None
    
    def convert_to_wav(self, input_path: Union[str, Path], 
                      output_path: Optional[Union[str, Path]] = None,
                      sample_rate: int = 16000) -> Path:
        """Convert audio file to WAV format.
        
        Args:
            input_path: Input audio file path
            output_path: Output WAV file path (optional)
            sample_rate: Target sample rate
            
        Returns:
            Path to converted WAV file
        """
        if not SOUNDFILE_AVAILABLE:
            raise ImportError("soundfile is required for audio conversion")
        
        input_path = Path(input_path)
        
        if output_path is None:
            if self.temp_dir is None:
                self.temp_dir = tempfile.mkdtemp()
            output_path = Path(self.temp_dir) / f"{input_path.stem}.wav"
        else:
            output_path = Path(output_path)
        
        logger.info(f"Converting {input_path.name} to WAV format")
        
        try:
            # Read input audio
            data, orig_sample_rate = sf.read(input_path)
            
            # Resample if necessary
            if orig_sample_rate != sample_rate and NUMPY_AVAILABLE:
                # Simple resampling (for better quality, use librosa)
                ratio = sample_rate / orig_sample_rate
                new_length = int(len(data) * ratio)
                data = np.interp(np.linspace(0, len(data), new_length), 
                               np.arange(len(data)), data)
            
            # Write as WAV
            sf.write(output_path, data, sample_rate)
            
            logger.info(f"Audio converted and saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Audio conversion failed: {e}")
            raise
    
    def cleanup_temp_files(self):
        """Clean up temporary files."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            import shutil
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None
            logger.info("Temporary files cleaned up")


class VoiceRAGASR:
    """Integrated ASR component for the Voice RAG system."""
    
    def __init__(self, config: VoiceRAGConfig):
        """Initialize Voice RAG ASR component.
        
        Args:
            config: System configuration
        """
        self.config = config
        self.whisper = WhisperASR(model_name=config.whisper_model)
        self.audio_processor = AudioProcessor()
        self.metrics_collector: Optional[MetricsCollector] = None
        
        logger.info("Voice RAG ASR component initialized")
    
    def transcribe_for_rag(self, audio_path: Union[str, Path], 
                          query_id: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio file for RAG processing.
        
        Args:
            audio_path: Path to audio file
            query_id: Optional query identifier for metrics
            
        Returns:
            Transcription result with RAG-specific processing
        """
        # Validate audio file
        validation = self.whisper.validate_audio_file(audio_path)
        if not validation["valid"]:
            raise ValueError(f"Invalid audio file: {validation['error']}")
        
        # Record start time for metrics
        start_time = time.time()
        
        # Transcribe
        result = self.whisper.transcribe_file(audio_path)
        
        # Record ASR latency in metrics if collector is available
        if self.metrics_collector and query_id:
            self.metrics_collector.record_asr_latency(result["transcription_time"])
        
        # Post-process text for RAG
        if result["success"]:
            # Clean up transcription
            text = result["text"].strip()
            
            # Remove common transcription artifacts
            text = text.replace("...", "")
            text = " ".join(text.split())  # Normalize whitespace
            
            # Add RAG-specific metadata
            result["cleaned_text"] = text
            result["text_length"] = len(text)
            result["word_count"] = len(text.split())
            result["suitable_for_rag"] = len(text.split()) >= 3  # Minimum query length
            
            if not result["suitable_for_rag"]:
                logger.warning(f"Transcribed text may be too short for effective RAG: '{text}'")
        
        total_time = time.time() - start_time
        result["total_asr_time"] = total_time
        
        logger.info(f"ASR processing completed in {total_time:.3f}s")
        
        return result
    
    def set_metrics_collector(self, metrics_collector: MetricsCollector):
        """Set metrics collector for ASR component.
        
        Args:
            metrics_collector: MetricsCollector instance
        """
        self.metrics_collector = metrics_collector
    
    def cleanup(self):
        """Clean up resources."""
        self.audio_processor.cleanup_temp_files()


def main():
    """Example usage of ASR components."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Test ASR functionality")
    parser.add_argument("--audio-file", help="Single audio file to transcribe")
    parser.add_argument("--audio-dir", help="Directory of audio files to transcribe")
    parser.add_argument("--model", default="medium", help="Whisper model size")
    parser.add_argument("--output", help="Output JSON file for results")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Create ASR instance
        asr = WhisperASR(model_name=args.model)
        
        results = []
        
        # Process single file
        if args.audio_file:
            result = asr.transcribe_file(args.audio_file)
            results.append(result)
            print(f"Transcription: {result['text']}")
        
        # Process directory
        elif args.audio_dir:
            audio_dir = Path(args.audio_dir)
            audio_files = []
            
            for ext in asr.get_supported_formats():
                audio_files.extend(audio_dir.glob(f"*{ext}"))
            
            if audio_files:
                results = asr.transcribe_batch(audio_files)
                
                # Print summary
                successful = len([r for r in results if r["success"]])
                print(f"Transcribed {successful}/{len(results)} files successfully")
            else:
                print("No audio files found in directory")
        
        else:
            print("Please specify either --audio-file or --audio-dir")
            return 1
        
        # Save results
        if args.output and results:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"Results saved to {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())