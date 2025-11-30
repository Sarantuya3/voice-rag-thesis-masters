"""Metrics collection and evaluation for the voice-based RAG system."""

import json
import time
import threading

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class LatencyMetrics:
    """Latency measurements for different pipeline components."""
    asr_latency: float = 0.0  # Speech-to-text latency
    retrieval_latency: float = 0.0  # Document retrieval latency
    llm_latency: float = 0.0  # LLM inference latency
    tts_latency: float = 0.0  # Text-to-speech latency
    total_latency: float = 0.0  # End-to-end latency
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ResourceMetrics:
    """Resource utilization measurements."""
    gpu_memory_used: float = 0.0  # GPU memory in MB
    gpu_memory_total: float = 0.0  # Total GPU memory in MB
    gpu_utilization: float = 0.0  # GPU utilization percentage
    cpu_utilization: float = 0.0  # CPU utilization percentage
    ram_used: float = 0.0  # RAM used in MB
    ram_total: float = 0.0  # Total RAM in MB
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class QualityMetrics:
    """Quality measurements for RAG responses."""
    answer_relevance: Optional[float] = None  # How relevant is the answer to the question
    faithfulness: Optional[float] = None  # How faithful is the answer to retrieved context
    context_precision: Optional[float] = None  # Quality of retrieved documents
    context_recall: Optional[float] = None  # Coverage of relevant documents
    hallucination_rate: Optional[float] = None  # Rate of hallucinated information
    
    # Manual evaluation scores (0-5 scale)
    human_relevance_score: Optional[int] = None
    human_accuracy_score: Optional[int] = None
    human_completeness_score: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Optional[Union[float, int]]]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class RetrievalMetrics:
    """Metrics specific to document retrieval."""
    num_chunks_retrieved: int = 0
    retrieval_scores: List[float] = field(default_factory=list)
    retrieved_doc_names: List[str] = field(default_factory=list)
    avg_retrieval_score: float = 0.0
    min_retrieval_score: float = 0.0
    max_retrieval_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class QueryMetrics:
    """Complete metrics for a single query."""
    query_id: str
    audio_file: Optional[str] = None
    query_text: str = ""
    response_text: str = ""
    ground_truth: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Component metrics
    latency: LatencyMetrics = field(default_factory=LatencyMetrics)
    resources: ResourceMetrics = field(default_factory=ResourceMetrics)
    quality: QualityMetrics = field(default_factory=QualityMetrics)
    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    
    # Model information
    model_name: str = ""
    model_size: str = ""
    
    # Error information
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        # Convert nested dataclasses
        result['latency'] = self.latency.to_dict()
        result['resources'] = self.resources.to_dict()
        result['quality'] = self.quality.to_dict()
        result['retrieval'] = self.retrieval.to_dict()
        return result


class ResourceMonitor:
    """Monitor system resources during processing."""
    
    def __init__(self, interval: float = 1.0):
        """Initialize resource monitor.
        
        Args:
            interval: Monitoring interval in seconds
        """
        self.interval = interval
        self.monitoring = False
        self.metrics = []
        self.thread = None
        
        # Check if GPU monitoring is available
        try:
            import pynvml
            pynvml.nvmlInit()
            self.gpu_available = True
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except (ImportError, Exception):
            self.gpu_available = False
            logger.warning("GPU monitoring not available")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                metrics = self._collect_current_metrics()
                self.metrics.append(metrics)
                time.sleep(self.interval)
            except Exception as e:
                logger.error(f"Error in resource monitoring: {e}")
                break
    
    def _collect_current_metrics(self) -> ResourceMetrics:
        """Collect current resource metrics."""
        metrics = ResourceMetrics()
        
        # CPU and RAM (only if psutil is available)
        if PSUTIL_AVAILABLE:
            metrics.cpu_utilization = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            metrics.ram_used = memory.used / (1024 * 1024)  # MB
            metrics.ram_total = memory.total / (1024 * 1024)  # MB
        
        # GPU metrics
        if self.gpu_available:
            try:
                import pynvml
                
                # GPU memory
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                metrics.gpu_memory_used = mem_info.used / (1024 * 1024)  # MB
                metrics.gpu_memory_total = mem_info.total / (1024 * 1024)  # MB
                
                # GPU utilization
                util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
                metrics.gpu_utilization = util.gpu
                
            except Exception as e:
                logger.warning(f"Failed to collect GPU metrics: {e}")
        
        return metrics
    
    def start_monitoring(self):
        """Start resource monitoring."""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.metrics = []
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        logger.info("Resource monitoring started")
    
    def stop_monitoring(self) -> ResourceMetrics:
        """Stop monitoring and return average metrics."""
        if not self.monitoring:
            return ResourceMetrics()
        
        self.monitoring = False
        if self.thread:
            self.thread.join(timeout=2.0)
        
        logger.info("Resource monitoring stopped")
        
        # Calculate averages
        if not self.metrics:
            return ResourceMetrics()
        
        avg_metrics = ResourceMetrics()
        n = len(self.metrics)
        
        for metrics in self.metrics:
            avg_metrics.cpu_utilization += metrics.cpu_utilization
            avg_metrics.ram_used += metrics.ram_used
            avg_metrics.ram_total = metrics.ram_total  # This should be constant
            avg_metrics.gpu_memory_used += metrics.gpu_memory_used
            avg_metrics.gpu_memory_total = metrics.gpu_memory_total  # This should be constant
            avg_metrics.gpu_utilization += metrics.gpu_utilization
        
        # Calculate averages
        avg_metrics.cpu_utilization /= n
        avg_metrics.ram_used /= n
        avg_metrics.gpu_memory_used /= n
        avg_metrics.gpu_utilization /= n
        
        return avg_metrics


class MetricsCollector:
    """Central metrics collection and management."""
    
    def __init__(self, output_dir: Path):
        """Initialize metrics collector.
        
        Args:
            output_dir: Directory to save metrics files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.queries: List[QueryMetrics] = []
        self.resource_monitor = ResourceMonitor()
        
        # Current query being processed
        self.current_query: Optional[QueryMetrics] = None
        self.start_time: float = 0.0
    
    def start_query(self, query_id: str, query_text: str, audio_file: Optional[str] = None, 
                   ground_truth: Optional[str] = None, model_name: str = "", 
                   model_size: str = "") -> QueryMetrics:
        """Start measuring a new query.
        
        Args:
            query_id: Unique identifier for the query
            query_text: The query text
            audio_file: Path to audio file if using voice input
            ground_truth: Expected answer for evaluation
            model_name: Name of the model being used
            model_size: Size of the model (8b, 70b, etc.)
            
        Returns:
            QueryMetrics object for this query
        """
        self.current_query = QueryMetrics(
            query_id=query_id,
            audio_file=audio_file,
            query_text=query_text,
            ground_truth=ground_truth,
            model_name=model_name,
            model_size=model_size
        )
        
        self.start_time = time.time()
        self.resource_monitor.start_monitoring()
        
        logger.info(f"Started measuring query: {query_id}")
        return self.current_query
    
    def record_asr_latency(self, latency: float):
        """Record ASR processing time."""
        if self.current_query:
            self.current_query.latency.asr_latency = latency
    
    def record_retrieval_latency(self, latency: float):
        """Record retrieval processing time."""
        if self.current_query:
            self.current_query.latency.retrieval_latency = latency
    
    def record_llm_latency(self, latency: float):
        """Record LLM inference time."""
        if self.current_query:
            self.current_query.latency.llm_latency = latency
    
    def record_tts_latency(self, latency: float):
        """Record TTS processing time."""
        if self.current_query:
            self.current_query.latency.tts_latency = latency
    
    def record_retrieval_results(self, chunks: List[Dict[str, Any]], scores: List[float]):
        """Record retrieval results and metrics.
        
        Args:
            chunks: Retrieved document chunks with metadata
            scores: Similarity scores for each chunk
        """
        if not self.current_query:
            return
        
        self.current_query.retrieval.num_chunks_retrieved = len(chunks)
        self.current_query.retrieval.retrieval_scores = scores
        
        # Extract document names from chunks
        doc_names = []
        for chunk in chunks:
            doc_name = chunk.get('metadata', {}).get('file_name', 'unknown')
            doc_names.append(doc_name)
        
        self.current_query.retrieval.retrieved_doc_names = doc_names
        
        # Calculate score statistics
        if scores:
            self.current_query.retrieval.avg_retrieval_score = sum(scores) / len(scores)
            self.current_query.retrieval.min_retrieval_score = min(scores)
            self.current_query.retrieval.max_retrieval_score = max(scores)
    
    def record_response(self, response_text: str):
        """Record the generated response."""
        if self.current_query:
            self.current_query.response_text = response_text
    
    def record_error(self, error: str):
        """Record an error that occurred during processing."""
        if self.current_query:
            self.current_query.error = error
    
    def finish_query(self) -> QueryMetrics:
        """Finish measuring the current query and save metrics.
        
        Returns:
            Completed QueryMetrics object
        """
        if not self.current_query:
            raise ValueError("No query is currently being measured")
        
        # Calculate total latency
        total_time = time.time() - self.start_time
        self.current_query.latency.total_latency = total_time
        
        # Stop resource monitoring and get average metrics
        resource_metrics = self.resource_monitor.stop_monitoring()
        self.current_query.resources = resource_metrics
        
        # Add to queries list
        self.queries.append(self.current_query)
        
        logger.info(f"Finished measuring query: {self.current_query.query_id}")
        
        # Save current state
        self.save_metrics()
        
        query = self.current_query
        self.current_query = None
        return query
    
    def save_metrics(self, filename: Optional[str] = None):
        """Save all collected metrics to JSON file.
        
        Args:
            filename: Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.json"
        
        output_file = self.output_dir / filename
        
        # Prepare data for JSON serialization
        data = {
            "experiment_info": {
                "timestamp": datetime.now().isoformat(),
                "total_queries": len(self.queries),
                "output_directory": str(self.output_dir)
            },
            "queries": [query.to_dict() for query in self.queries],
            "summary_stats": self._calculate_summary_stats()
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Metrics saved to {output_file}")
    
    def _calculate_summary_stats(self) -> Dict[str, Any]:
        """Calculate summary statistics across all queries."""
        if not self.queries:
            return {}
        
        # Extract latencies
        total_latencies = [q.latency.total_latency for q in self.queries if q.latency.total_latency > 0]
        asr_latencies = [q.latency.asr_latency for q in self.queries if q.latency.asr_latency > 0]
        llm_latencies = [q.latency.llm_latency for q in self.queries if q.latency.llm_latency > 0]
        
        def safe_avg(values):
            return sum(values) / len(values) if values else 0.0
        
        def safe_min_max(values):
            if values:
                return min(values), max(values)
            return 0.0, 0.0
        
        stats = {
            "latency_stats": {
                "avg_total_latency": safe_avg(total_latencies),
                "min_total_latency": safe_min_max(total_latencies)[0],
                "max_total_latency": safe_min_max(total_latencies)[1],
                "avg_asr_latency": safe_avg(asr_latencies),
                "avg_llm_latency": safe_avg(llm_latencies),
            },
            "retrieval_stats": {
                "avg_chunks_retrieved": safe_avg([q.retrieval.num_chunks_retrieved for q in self.queries]),
                "avg_retrieval_score": safe_avg([q.retrieval.avg_retrieval_score for q in self.queries if q.retrieval.avg_retrieval_score > 0])
            },
            "error_stats": {
                "total_errors": len([q for q in self.queries if q.error]),
                "error_rate": len([q for q in self.queries if q.error]) / len(self.queries) if self.queries else 0.0
            }
        }
        
        return stats
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics for all collected queries.

        Returns:
            Dictionary with summary statistics
        """
        return self._calculate_summary_stats()

    def load_metrics(self, filename: str) -> List[QueryMetrics]:
        """Load metrics from a JSON file.

        Args:
            filename: Name of the metrics file to load

        Returns:
            List of QueryMetrics objects
        """
        filepath = self.output_dir / filename

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Convert back to QueryMetrics objects
        queries = []
        for query_data in data.get('queries', []):
            # This is a simplified conversion - in practice you might want
            # more robust deserialization
            query = QueryMetrics(
                query_id=query_data['query_id'],
                audio_file=query_data.get('audio_file'),
                query_text=query_data['query_text'],
                response_text=query_data['response_text'],
                ground_truth=query_data.get('ground_truth'),
                timestamp=query_data['timestamp'],
                model_name=query_data['model_name'],
                model_size=query_data['model_size'],
                error=query_data.get('error')
            )
            queries.append(query)

        return queries


def main():
    """Example usage of metrics collection."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test metrics collection")
    parser.add_argument("--output-dir", default="test_metrics", help="Output directory")
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create metrics collector
    collector = MetricsCollector(Path(args.output_dir))
    
    # Simulate a query
    query = collector.start_query(
        query_id="test_001",
        query_text="What is retrieval-augmented generation?",
        model_name="llama3",
        model_size="8b"
    )
    
    # Simulate processing steps
    time.sleep(0.1)  # Simulate ASR
    collector.record_asr_latency(0.1)
    
    time.sleep(0.2)  # Simulate retrieval
    collector.record_retrieval_latency(0.2)
    
    # Simulate retrieval results
    chunks = [{"metadata": {"file_name": "doc1.pdf"}}, {"metadata": {"file_name": "doc2.pdf"}}]
    scores = [0.85, 0.72]
    collector.record_retrieval_results(chunks, scores)
    
    time.sleep(0.5)  # Simulate LLM
    collector.record_llm_latency(0.5)
    
    collector.record_response("RAG is a technique that combines retrieval with generation...")
    
    # Finish query
    final_query = collector.finish_query()
    
    print(f"Query completed: {final_query.query_id}")
    print(f"Total latency: {final_query.latency.total_latency:.3f}s")
    print(f"Retrieved {final_query.retrieval.num_chunks_retrieved} chunks")


if __name__ == "__main__":
    main()