# AI Customer Support Chatbot

A portfolio-ready customer support chatbot prototype. It uses a TF-IDF vectorizer and cosine similarity to retrieve the most relevant answer from a small FAQ knowledge base. A confidence threshold prevents the bot from confidently answering unrelated questions and flags uncertain queries for human support.

## Features
- Natural-language matching against an editable FAQ knowledge base
- TF-IDF features with unigrams and bigrams
- Cosine-similarity ranking
- Configurable confidence threshold and safe fallback
- Streamlit chat interface and conversation history
- Basic automated tests and a small evaluation script

## Project structure
```text
customer_support_chatbot/
├── app.py                 # Streamlit interface
├── evaluate.py            # Reproducible baseline evaluation
├── data/faq.json          # Editable support knowledge base
├── src/
│   ├── __init__.py
│   └── chatbot.py         # Retrieval engine
├── tests/
│   └── test_chatbot.py    # Unit tests
├── requirements.txt
└── .gitignore
```

## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment:
- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and launch:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run tests and evaluation
```bash
pytest -q
python evaluate.py
```

## How it works
1. FAQ questions are transformed into TF-IDF vectors when the bot loads.
2. A customer message is transformed using the same vectorizer.
3. Cosine similarity ranks the stored questions against the customer message.
4. The answer associated with the best match is returned only if its score reaches the configured threshold; otherwise, the bot recommends human support.

## Limitations and next steps
This is a retrieval-based baseline, not a generative LLM chatbot. Similarity scores are not calibrated probabilities and the threshold should be tuned on a larger, representative validation set. The sample FAQ is synthetic demo content and should be replaced with an organization's approved support documentation before real deployment.

Suggested extensions:
- Add semantic embeddings (Sentence Transformers) and compare retrieval metrics.
- Build a RAG pipeline over PDF / website knowledge sources.
- Add multilingual Arabic-English support.
- Store conversations and escalation tickets in a database.
- Add authentication, monitoring, privacy controls, and API deployment.
