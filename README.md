# Models

No model weights are committed to this repository. They are downloaded by Hugging Face Transformers / Sentence Transformers on first run and cached locally.

- Main LLM: `Qwen/Qwen2.5-1.5B-Instruct`
- Quick-mode LLM: `Qwen/Qwen2.5-0.5B-Instruct`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

Recreate/download by launching `streamlit run src/app.py` (main model) or setting `STUDY_ASSISTANT_QUICK=1` first (quick model). The embedding model is downloaded when the knowledge base is initialized. Ensure internet access and review the respective model licenses before redistribution.
