"""Query engine wrapper with enhanced functionality for the RAG pipeline."""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

# Import the RAG pipeline
from .rag_pipeline import RAGPipeline, create_rag_pipeline
from ..utils.config import VoiceRAGConfig
from ..evaluation.metrics import MetricsCollector

logger = logging.getLogger(__name__)


class EnhancedQueryEngine:
    """Enhanced query engine with caching, batching, and advanced features."""
    
    def __init__(self, config: VoiceRAGConfig, model_size: str = "8b"):
        """Initialize enhanced query engine.
        
        Args:
            config: Configuration object
            model_size: Size of the model to use
        """
        self.config = config
        self.model_size = model_size
        
        # Initialize RAG pipeline
        self.rag_pipeline = create_rag_pipeline(config, model_size)
        
        # Query cache for repeated queries
        self.query_cache: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self.use_cache = True
        
        # Metrics
        self.metrics_collector: Optional[MetricsCollector] = None
        
        logger.info(f"Enhanced query engine initialized with {model_size} model")
    
    def initialize(self, documents_dir: Path, force_reindex: bool = False) -> int:
        """Initialize the query engine with documents.
        
        Args:
            documents_dir: Directory containing documents to index
            force_reindex: Whether to force reindexing
            
        Returns:
            Number of documents indexed
        """
        logger.info("Initializing query engine...")
        
        # Ingest documents
        num_docs = self.rag_pipeline.ingest_documents(
            documents_dir,
            force_reindex=force_reindex
        )
        
        # Setup query engine
        self.rag_pipeline.setup_query_engine()
        
        logger.info(f"Query engine initialized with {num_docs} documents")
        return num_docs
    
    def query(self, query_text: str, query_id: Optional[str] = None, 
              use_cache: Optional[bool] = None) -> Tuple[str, Dict[str, Any]]:
        """Execute a query with caching support.
        
        Args:
            query_text: The query text
            query_id: Optional query identifier
            use_cache: Whether to use cache (overrides default)
            
        Returns:
            Tuple of (response_text, metadata)
        """
        # Determine if we should use cache
        should_use_cache = use_cache if use_cache is not None else self.use_cache
        
        # Check cache first
        cache_key = f"{query_text.strip().lower()}_{self.model_size}"
        if should_use_cache and cache_key in self.query_cache:
            logger.info(f"Using cached result for query: {query_text[:50]}...")
            response, metadata = self.query_cache[cache_key]
            metadata["from_cache"] = True
            return response, metadata
        
        # Execute query
        start_time = time.time()
        response, metadata = self.rag_pipeline.query(query_text, query_id)
        
        # Add timing information
        metadata["total_query_time"] = time.time() - start_time
        metadata["from_cache"] = False
        
        # Cache the result
        if should_use_cache:
            self.query_cache[cache_key] = (response, metadata.copy())
        
        return response, metadata
    
    def batch_query(self, queries: List[Dict[str, Any]], 
                   show_progress: bool = True) -> List[Dict[str, Any]]:
        """Execute multiple queries in batch.
        
        Args:
            queries: List of query dictionaries with 'text' and optional 'id'
            show_progress: Whether to show progress information
            
        Returns:
            List of result dictionaries
        """
        results = []
        total_queries = len(queries)
        
        logger.info(f"Executing batch of {total_queries} queries")
        
        for i, query_info in enumerate(queries, 1):
            if show_progress:
                logger.info(f"Processing query {i}/{total_queries}: {query_info['text'][:50]}...")
            
            try:
                response, metadata = self.query(
                    query_info['text'],
                    query_info.get('id', f"batch_{i}")
                )
                
                result = {
                    "query_id": query_info.get('id', f"batch_{i}"),
                    "query_text": query_info['text'],
                    "response": response,
                    "metadata": metadata,
                    "success": True,
                    "error": None
                }
                
            except Exception as e:
                logger.error(f"Query {i} failed: {e}")
                result = {
                    "query_id": query_info.get('id', f"batch_{i}"),
                    "query_text": query_info['text'],
                    "response": None,
                    "metadata": {},
                    "success": False,
                    "error": str(e)
                }
            
            results.append(result)
        
        # Calculate batch statistics
        successful = len([r for r in results if r['success']])
        failed = len(results) - successful
        
        logger.info(f"Batch completed: {successful} successful, {failed} failed")
        
        return results
    
    def evaluate_query_quality(self, query_text: str, ground_truth: str,
                              relevant_docs: Optional[List[str]] = None) -> Dict[str, float]:
        """Evaluate query quality against ground truth.
        
        Args:
            query_text: The query text
            ground_truth: Expected answer
            relevant_docs: List of relevant document names
            
        Returns:
            Dictionary of quality metrics
        """
        try:
            response, metadata = self.query(query_text)
            
            # Basic text similarity (simple implementation)
            response_words = set(response.lower().split())
            truth_words = set(ground_truth.lower().split())
            
            # Calculate overlap-based similarity
            intersection = response_words.intersection(truth_words)
            union = response_words.union(truth_words)
            
            similarity = len(intersection) / len(union) if union else 0.0
            
            # Evaluate retrieval quality
            retrieval_precision = 0.0
            if relevant_docs and metadata.get('source_nodes'):
                retrieved_docs = set()
                for node in metadata['source_nodes']:
                    doc_name = node.get('metadata', {}).get('file_name', '')
                    retrieved_docs.add(doc_name)
                
                relevant_set = set(relevant_docs)
                retrieved_relevant = retrieved_docs.intersection(relevant_set)
                
                if retrieved_docs:
                    retrieval_precision = len(retrieved_relevant) / len(retrieved_docs)
            
            # Response length analysis
            response_length = len(response.split())
            truth_length = len(ground_truth.split())
            length_ratio = response_length / truth_length if truth_length > 0 else 0.0
            
            return {
                "text_similarity": similarity,
                "retrieval_precision": retrieval_precision,
                "response_length": response_length,
                "ground_truth_length": truth_length,
                "length_ratio": length_ratio,
                "num_retrieved_chunks": len(metadata.get('source_nodes', [])),
                "avg_retrieval_score": sum(metadata.get('retrieval_scores', [])) / len(metadata.get('retrieval_scores', [1])),
                "query_latency": metadata.get('total_query_time', 0.0)
            }
            
        except Exception as e:
            logger.error(f"Quality evaluation failed: {e}")
            return {"error": str(e)}
    
    def analyze_retrieval(self, query_text: str) -> Dict[str, Any]:
        """Analyze retrieval results without generation.
        
        Args:
            query_text: The query text
            
        Returns:
            Analysis of retrieval results
        """
        try:
            nodes = self.rag_pipeline.get_retriever_results(query_text)
            
            analysis = {
                "num_retrieved": len(nodes),
                "retrieval_scores": [node.score for node in nodes],
                "documents": [],
                "score_stats": {}
            }
            
            # Analyze each retrieved node
            for i, node in enumerate(nodes):
                doc_info = {
                    "rank": i + 1,
                    "score": node.score,
                    "text_preview": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                    "metadata": node.node.metadata,
                    "node_id": node.node.node_id
                }
                analysis["documents"].append(doc_info)
            
            # Calculate score statistics
            scores = analysis["retrieval_scores"]
            if scores:
                analysis["score_stats"] = {
                    "mean": sum(scores) / len(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "range": max(scores) - min(scores)
                }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Retrieval analysis failed: {e}")
            return {"error": str(e)}
    
    def get_similar_queries(self, query_text: str, top_k: int = 5) -> List[str]:
        """Find similar queries from cache.
        
        Args:
            query_text: The query text
            top_k: Number of similar queries to return
            
        Returns:
            List of similar query texts
        """
        if not self.query_cache:
            return []
        
        query_words = set(query_text.lower().split())
        similarities = []
        
        for cached_key in self.query_cache.keys():
            # Extract original query from cache key (remove model size suffix)
            cached_query = "_".join(cached_key.split("_")[:-1])
            cached_words = set(cached_query.split())
            
            # Calculate Jaccard similarity
            intersection = query_words.intersection(cached_words)
            union = query_words.union(cached_words)
            similarity = len(intersection) / len(union) if union else 0.0
            
            similarities.append((cached_query, similarity))
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [query for query, sim in similarities[:top_k] if sim > 0.1]
    
    def clear_cache(self):
        """Clear the query cache."""
        self.query_cache.clear()
        logger.info("Query cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about the query cache.
        
        Returns:
            Dictionary with cache statistics
        """
        return {
            "cache_size": len(self.query_cache),
            "cache_enabled": self.use_cache,
            "cached_queries": list(self.query_cache.keys())
        }
    
    def set_metrics_collector(self, metrics_collector: MetricsCollector):
        """Set metrics collector for this query engine.
        
        Args:
            metrics_collector: MetricsCollector instance
        """
        self.metrics_collector = metrics_collector
        self.rag_pipeline.set_metrics_collector(metrics_collector)
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics.
        
        Returns:
            Dictionary with system statistics
        """
        stats = {
            "model_info": {
                "model_size": self.model_size,
                "model_config": self.rag_pipeline.model_config.__dict__
            },
            "index_stats": self.rag_pipeline.get_index_stats(),
            "cache_stats": self.get_cache_stats(),
            "config": {
                "embedding_model": self.config.embedding_model,
                "chunk_size": self.config.chunking.chunk_size,
                "chunk_overlap": self.config.chunking.chunk_overlap,
                "top_k": self.config.retrieval.top_k
            }
        }
        
        return stats


def main():
    """Example usage of enhanced query engine."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Test enhanced query engine")
    parser.add_argument("--docs-dir", required=True, help="Directory containing documents")
    parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    parser.add_argument("--queries-file", help="JSON file with queries to test")
    parser.add_argument("--query", help="Single test query")
    parser.add_argument("--force-reindex", action="store_true", help="Force reindexing")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create config
    config = VoiceRAGConfig()
    
    try:
        # Create query engine
        engine = EnhancedQueryEngine(config, args.model_size)
        
        if args.no_cache:
            engine.use_cache = False
        
        # Initialize with documents
        num_docs = engine.initialize(
            Path(args.docs_dir),
            force_reindex=args.force_reindex
        )
        print(f"Initialized with {num_docs} documents")
        
        # Test single query
        if args.query:
            print(f"\nQuery: {args.query}")
            response, metadata = engine.query(args.query)
            print(f"Response: {response}")
            print(f"Metadata: {json.dumps(metadata, indent=2, default=str)}")
        
        # Test batch queries
        if args.queries_file:
            with open(args.queries_file, 'r') as f:
                queries_data = json.load(f)
            
            # Convert to expected format
            queries = [{"text": q["question"], "id": str(q["id"])} for q in queries_data]
            
            print(f"\nProcessing {len(queries)} queries from file...")
            results = engine.batch_query(queries)
            
            # Show summary
            successful = len([r for r in results if r['success']])
            print(f"Batch results: {successful}/{len(results)} successful")
        
        # Show system stats
        stats = engine.get_system_stats()
        print(f"\nSystem stats: {json.dumps(stats, indent=2, default=str)}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())