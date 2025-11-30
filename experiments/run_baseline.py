# Fix for ChromaDB SQLite version requirement
import sys
__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.rag_pipeline import RAGPipeline
from src.utils.config import VoiceRAGConfig
import json

def run_baseline():
    # Load Questions
    with open("elte/elte_qa_50_unique.json", "r") as f:
        questions = json.load(f)

    # Initialize ONLY the LLM (We will access it directly)
    # We use the pipeline just to load the config/connection
    config = VoiceRAGConfig()
    # We assume Ollama is running

    print("Running Baseline (LLM Only - No Context)...")

    results = []
    correct_count = 0

    rag = RAGPipeline(config, model_size="8b") 
    # Note: We are manually calling the LLM without the retriever
    
    for q in questions:
        print(f"Testing Q{q['id']}...")
        
        # PROMPT WITHOUT CONTEXT
        prompt = f"""You are an assistant. Answer this question about ELTE University regulations.
        If you do not know the specific answer, say "I do not know".
        
        Question: {q['question']}
        Answer:"""
        
        # Direct generation via Ollama
        response = rag.llm.complete(prompt).text
        
        # Simple check (You can do manual verification later)
        print(f"   GT Answer: {q['answer']}")
        print(f"   LLM Answer: {response}\n")
        
        results.append({
            "id": q["id"],
            "llm_response": response,
            "ground_truth": q["answer"]
        })

    # Save for manual review
    with open("experiments/results/baseline_no_rag.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    run_baseline()
