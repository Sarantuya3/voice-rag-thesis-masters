# Voice-Based On-Premise RAG System - Thesis Project

## Project Overview

**Thesis Title:** Performance Analysis of On-Premise Voice-Based RAG Systems

**Objective:** Build and evaluate a complete voice-based RAG system that runs entirely on-premise (no cloud services) for analyzing course materials.

This system integrates Automatic Speech Recognition (ASR), Retrieval-Augmented Generation (RAG), and Text-to-Speech (TTS) to create a voice-in, voice-out conversational AI.

## Key Features

*   **Voice-in, Voice-out:** Complete end-to-end voice interaction.
*   **On-Premise:** Designed to run locally without external cloud APIs.
*   **RAG Pipeline:** Uses LlamaIndex and ChromaDB for efficient document retrieval.
*   **LLM:** Supports Llama 3 (8B and 70B models) via Ollama.
*   **ASR:** Uses OpenAI's Whisper model.
*   **TTS:** Uses Coqui TTS for high-quality speech synthesis.

## Project Structure

```
voice-rag-thesis/
├── data/
│   ├── course_materials/          # Place your PDF/document files here
│   └── ...
├── experiments/
│   └── run_experiments_e2e.py     # Main script for running end-to-end experiments
├── src/
│   ├── speech/                    # ASR and TTS components
│   ├── retrieval/                 # RAG pipeline and query engine
│   ├── evaluation/                # Metrics collection
│   └── utils/                     # Configuration utilities
├── voice_rag_pipeline.py          # Main application pipeline (CLI)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Setup

1.  **Prerequisites:**
    *   Python 3.10
    *   [Ollama](https://ollama.ai/) installed and running.
    *   FFmpeg (required for audio processing).

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download Models:**
    *   Pull the Llama 3 models using Ollama:
        ```bash
        ollama pull llama3:8b-instruct-q4_K_M
        # Optional: ollama pull llama3:70b-instruct-q4_K_M
        ```

## Usage

### 1. Main Pipeline (`voice_rag_pipeline.py`)

This script provides a CLI for interacting with the Voice RAG system.

**Initialize the Pipeline (Ingest Documents):**
```bash
python voice_rag_pipeline.py init --docs-dir path/to/your/documents
```

**Run a Voice Query:**
```bash
python voice_rag_pipeline.py query-voice --docs-dir path/to/docs --audio path/to/question.wav --output-audio path/to/response.wav
```

**Run a Text Query (for testing RAG+TTS):**
```bash
python voice_rag_pipeline.py query-text --docs-dir path/to/docs --text "What is the main topic?" --output-audio path/to/response.wav
```

**Run a Demo:**
```bash
python voice_rag_pipeline.py demo
```

**Check Status:**
```bash
python voice_rag_pipeline.py status --docs-dir path/to/docs
```

### 2. Experiments (`experiments/run_experiments_e2e.py`)

This script is designed for running comprehensive end-to-end experiments to measure latency and accuracy (WER, CER, Hit Rate).

**Run Experiments:**
```bash
python experiments/run_experiments_e2e.py
```
*Note: You may need to adjust the configuration within the script or pass arguments if implemented.*

## Technical Architecture

**System Flow:**
```
Audio Input (.wav) 
  ↓
[ASR: Whisper] → Text Query
  ↓
[RAG: LlamaIndex + ChromaDB] → Retrieved Context
  ↓
[LLM: Llama 3] → Generated Response
  ↓
[TTS: Coqui] → Audio Output
```

## Metrics

The system collects various metrics for evaluation:
*   **Latency:** ASR, Retrieval, LLM, TTS, and End-to-End latency.
*   **Accuracy:** Word Error Rate (WER) and Character Error Rate (CER) for ASR.
*   **Retrieval Quality:** Hit Rate @ K.