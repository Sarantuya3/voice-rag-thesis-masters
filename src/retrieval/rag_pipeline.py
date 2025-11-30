"""Core RAG pipeline implementation using LlamaIndex."""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

# Core imports - these will be conditional based on availability
try:
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import NodeWithScore, TextNode
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core import PromptTemplate
    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False
    # Create dummy classes for type hints
    NodeWithScore = None
    TextNode = None

try:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

try:
    from llama_index.llms.ollama import Ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    from llama_index.vector_stores.chroma import ChromaVectorStore
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from ..utils.config import VoiceRAGConfig, ModelConfig
from ..evaluation.metrics import MetricsCollector


logger = logging.getLogger(__name__)


class RAGPipeline:
    """Core RAG pipeline for voice-based document retrieval and generation."""
    
    def __init__(self, config: VoiceRAGConfig, model_size: str = "8b"):
        """Initialize RAG pipeline.
        
        Args:
            config: Configuration object
            model_size: Size of the model to use ("8b" or "70b")
        """
        if not LLAMAINDEX_AVAILABLE:
            raise ImportError("LlamaIndex is not available. Please install: pip install llama-index")
        
        self.config = config
        self.model_size = model_size
        self.model_config = config.get_model_config(model_size)
        
        # Initialize components
        self.embedding_model = None
        self.llm = None
        self.vector_store = None
        self.index = None
        self.query_engine = None
        
        # Metrics collector
        self.metrics_collector: Optional[MetricsCollector] = None
        
        # Initialize pipeline
        self._setup_embedding_model()
        self._setup_llm()
        self._setup_vector_store()
        
        logger.info(f"RAG pipeline initialized with {model_size} model")
    
    def _setup_embedding_model(self):
        """Initialize embedding model."""
        if not EMBEDDINGS_AVAILABLE:
            raise ImportError("HuggingFace embeddings not available")

        logger.info(f"Loading embedding model: {self.config.embedding_model}")

        # Auto-detect device
        device = "cpu"
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except:
            pass

        self.embedding_model = HuggingFaceEmbedding(
            model_name=self.config.embedding_model,
            trust_remote_code=True,
            device=device
        )

        # Set global embedding model
        Settings.embed_model = self.embedding_model

        logger.info(f"Embedding model loaded successfully on device: {device}")
    
    def _setup_llm(self):
        """Initialize LLM."""
        if not OLLAMA_AVAILABLE:
            logger.warning("Ollama not available - queries will use default LLM")
            return
        
        logger.info(f"Setting up LLM: {self.model_config.model_id}")
        
        self.llm = Ollama(
            model=self.model_config.model_id,
            request_timeout=self.model_config.request_timeout,
            temperature=self.model_config.temperature,
            context_window=self.model_config.context_window
        )
        
        # Set global LLM
        Settings.llm = self.llm
        
        logger.info("LLM configured successfully")
    
    def _setup_vector_store(self):
        """Initialize vector store."""
        if not CHROMA_AVAILABLE:
            logger.warning("ChromaDB not available - using default vector store")
            return
        
        # Create vector store directory
        self.config.vector_store_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        chroma_client = chromadb.PersistentClient(path=str(self.config.vector_store_dir))
        
        # Create or get collection
        collection_name = f"voice_rag_{self.model_size}"
        try:
            chroma_collection = chroma_client.get_collection(collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except Exception:
            chroma_collection = chroma_client.create_collection(collection_name)
            logger.info(f"Created new collection: {collection_name}")
        
        # Create vector store
        self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        logger.info("Vector store initialized")
    
    def ingest_documents(self, documents_dir: Path, force_reindex: bool = False) -> int:
        """Ingest documents from directory into vector store.
        
        Args:
            documents_dir: Directory containing documents to ingest
            force_reindex: Whether to force reindexing even if index exists
            
        Returns:
            Number of documents ingested
        """
        if not LLAMAINDEX_AVAILABLE:
            raise RuntimeError("LlamaIndex not available")
        
        documents_dir = Path(documents_dir)
        if not documents_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {documents_dir}")
        
        logger.info(f"Ingesting documents from: {documents_dir}")
        
        # Check if index already exists and we're not forcing reindex
        if not force_reindex and self.index is not None:
            logger.info("Index already exists - use force_reindex=True to rebuild")
            return 0
        
        # Load documents
        reader = SimpleDirectoryReader(
            input_dir=str(documents_dir),
            recursive=True,
            required_exts=[".pdf", ".docx", ".txt", ".md"]
        )
        
        try:
            documents = reader.load_data()
            logger.info(f"Loaded {len(documents)} documents")
        except Exception as e:
            logger.error(f"Failed to load documents: {e}")
            raise
        
        if not documents:
            logger.warning("No documents found to ingest")
            return 0
        
        # Setup text splitter
        text_splitter = SentenceSplitter(
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            separator=self.config.chunking.separator
        )
        
        # Create index
        if self.vector_store:
            self.index = VectorStoreIndex.from_documents(
                documents,
                vector_store=self.vector_store,
                transformations=[text_splitter]
            )
        else:
            self.index = VectorStoreIndex.from_documents(
                documents,
                transformations=[text_splitter]
            )
        
        logger.info(f"Successfully ingested {len(documents)} documents")
        return len(documents)
    
    def setup_query_engine(self, similarity_top_k: Optional[int] = None) -> None:
        """Set up the query engine for RAG.
        
        Args:
            similarity_top_k: Number of top similar chunks to retrieve
        """
        if not self.index:
            raise RuntimeError("No index available - call ingest_documents first")
        
        top_k = similarity_top_k or self.config.retrieval.top_k
        
        # Create retriever
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k
        )
        
        # Custom prompt template for RAG
        qa_prompt = PromptTemplate(
            "Context information is below.\n"
            "---------------------\n"
            "{context_str}\n"
            "---------------------\n"
            "Given the context information and not prior knowledge, "
            "answer the query. If the context doesn't contain enough information "
            "to answer the query completely, say 'Based on the provided course materials, "
            "I can only partially answer this question' and provide what information is available. "
            "If the context doesn't contain the answer at all, say 'I cannot answer this "
            "based on the provided course materials.'\n\n"
            "Query: {query_str}\n"
            "Answer: "
        )
        
        # Create query engine
        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            text_qa_template=qa_prompt
        )
        
        logger.info(f"Query engine configured with top_k={top_k}")
    
    def query(self, query_text: str, query_id: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """Execute a RAG query.
        
        Args:
            query_text: The query text
            query_id: Optional query identifier for metrics
            
        Returns:
            Tuple of (response_text, metadata)
        """
        if not self.query_engine:
            raise RuntimeError("Query engine not set up - call setup_query_engine first")
        
        # Start timing
        start_time = time.time()
        
        # Record metrics if collector is available
        if self.metrics_collector and query_id:
            self.metrics_collector.record_retrieval_latency(0)  # Will be updated later
        
        try:
            # Execute query
            response = self.query_engine.query(query_text)
            
            # Calculate latency
            query_latency = time.time() - start_time
            
            # Extract response text
            response_text = str(response.response)
            
            # Extract metadata
            metadata = {
                "query_latency": query_latency,
                "source_nodes": [],
                "retrieval_scores": []
            }
            
            # Process source nodes
            if hasattr(response, 'source_nodes') and response.source_nodes:
                for i, node in enumerate(response.source_nodes):
                    if isinstance(node, NodeWithScore):
                        node_info = {
                            "node_id": node.node.node_id,
                            "text": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                            "score": node.score,
                            "metadata": node.node.metadata
                        }
                        metadata["source_nodes"].append(node_info)
                        metadata["retrieval_scores"].append(node.score)
            
            # Record metrics
            if self.metrics_collector and query_id:
                self.metrics_collector.record_llm_latency(query_latency)
                
                # Record retrieval results
                chunks = [{"metadata": node["metadata"]} for node in metadata["source_nodes"]]
                scores = metadata["retrieval_scores"]
                self.metrics_collector.record_retrieval_results(chunks, scores)
                
                self.metrics_collector.record_response(response_text)
            
            logger.info(f"Query completed in {query_latency:.3f}s, retrieved {len(metadata['source_nodes'])} chunks")
            
            return response_text, metadata
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            
            if self.metrics_collector and query_id:
                self.metrics_collector.record_error(str(e))
            
            raise
    
    def get_retriever_results(self, query_text: str) -> List[Any]:
        """Get raw retrieval results without LLM generation.
        
        Args:
            query_text: The query text
            
        Returns:
            List of retrieved nodes with scores
        """
        if not self.index:
            raise RuntimeError("No index available")
        
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=self.config.retrieval.top_k
        )
        
        return retriever.retrieve(query_text)
    
    def set_metrics_collector(self, metrics_collector: MetricsCollector):
        """Set metrics collector for this pipeline.
        
        Args:
            metrics_collector: MetricsCollector instance
        """
        self.metrics_collector = metrics_collector
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index.
        
        Returns:
            Dictionary with index statistics
        """
        if not self.index:
            return {"error": "No index available"}
        
        try:
            # Get basic stats
            stats = {
                "index_type": str(type(self.index).__name__),
                "embedding_model": self.config.embedding_model,
                "model_size": self.model_size,
                "chunk_size": self.config.chunking.chunk_size,
                "chunk_overlap": self.config.chunking.chunk_overlap,
                "top_k": self.config.retrieval.top_k
            }
            
            # Try to get more detailed stats if available
            if hasattr(self.index, 'index_struct'):
                stats["index_id"] = self.index.index_id
            
            return stats
            
        except Exception as e:
            return {"error": f"Failed to get stats: {e}"}


def create_rag_pipeline(config: VoiceRAGConfig, model_size: str = "8b") -> RAGPipeline:
    """Factory function to create a RAG pipeline.
    
    Args:
        config: Configuration object
        model_size: Size of the model to use
        
    Returns:
        Configured RAG pipeline
    """
    return RAGPipeline(config, model_size)


def main():
    """Example usage of RAG pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test RAG pipeline")
    parser.add_argument("--docs-dir", required=True, help="Directory containing documents")
    parser.add_argument("--model-size", choices=["8b", "70b"], default="8b", help="Model size")
    parser.add_argument("--query", help="Test query")
    parser.add_argument("--force-reindex", action="store_true", help="Force reindexing")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Create config
    config = VoiceRAGConfig()
    
    try:
        # Create pipeline
        pipeline = create_rag_pipeline(config, args.model_size)
        
        # Ingest documents
        num_docs = pipeline.ingest_documents(
            Path(args.docs_dir),
            force_reindex=args.force_reindex
        )
        print(f"Ingested {num_docs} documents")
        
        # Setup query engine
        pipeline.setup_query_engine()
        
        # Get index stats
        stats = pipeline.get_index_stats()
        print(f"Index stats: {stats}")
        
        # Test query if provided
        if args.query:
            print(f"\nQuery: {args.query}")
            response, metadata = pipeline.query(args.query)
            print(f"Response: {response}")
            print(f"Retrieved {len(metadata['source_nodes'])} chunks")
            
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())