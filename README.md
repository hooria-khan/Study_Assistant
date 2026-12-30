# Multi-Agent AI Study Assistant (LLM + RAG)

A local Streamlit study assistant that ingests text-based PDF notes, retrieves relevant passages with sentence embeddings and FAISS, and uses a Hugging Face instruction model for question answering and study tasks.

## Features
- PDF ingestion, text chunking and source/page tracking
- Retrieval-augmented question answering
- Short/detailed notes summarization
- MCQ, true/false and short-answer quiz generation
- Answer evaluation and weak-topic tracking
- Exam study-plan generation
- Coordinator that routes requests to the appropriate agent

## Requirements
Python 3.10 or 3.11 is recommended. A GPU is helpful but not mandatory. The first run downloads model weights from Hugging Face and therefore needs internet access. Use text-based PDFs; scanned image-only PDFs are not OCR'd.

## Install and run
```bash
git clone <YOUR_PRIVATE_REPOSITORY_URL>
cd <repository-folder>
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501). Upload one or more PDFs in the sidebar and click **Process notes** before using the tabs.

## Quick mode
Quick mode selects the smaller Qwen2.5-0.5B-Instruct model to reduce download and memory requirements. It is still a real model and first-run model download is required.
```bash
# Windows PowerShell
$env:STUDY_ASSISTANT_QUICK="1"; streamlit run src/app.py
# macOS/Linux
STUDY_ASSISTANT_QUICK=1 streamlit run src/app.py
```
Unset the variable (or open a fresh terminal) to use the default Qwen2.5-1.5B-Instruct model.

## Notebook workflow
Open `notebooks/Study_Assistant.ipynb` in Jupyter or Google Colab and execute cells in order. The original notebook includes a Colab upload path and a Cloudflare tunnel launch cell. For local use, put your notes PDF in the working directory and set `pdfs = ["notes.pdf"]`, or use the Streamlit interface.

## Project structure
- `src/study_assistant.py`: LLM, knowledge base and agent classes
- `src/app.py`: Streamlit user interface
- `notebooks/`: submitted implementation notebook
- `models/`: model instructions; Hugging Face weights are downloaded/cache-managed at runtime
- `reports/`: final report and printable step notebook
- `evidence/`: place genuine run screenshots and evidence PDF here
- `presentation/`: final presentation

## Reproducibility and limitations
The notebook defines the implementation. No pretrained weights are bundled because the Hugging Face model weights are large and have their own licensing terms. Run once with internet access to download them. The app currently has no formal benchmark dataset or computed accuracy/precision/recall/F1 report: quiz grading is a feature, not a validated model evaluation. Record actual test results in `experiment_log.csv` after running the system.

## Safety and privacy
Do not commit API keys, passwords, private notes, student data or other secrets. This project uses a public Hugging Face model and does not require an API key. Keep uploaded study PDFs private. Do not expose a public tunnel unless you understand who can access it.
