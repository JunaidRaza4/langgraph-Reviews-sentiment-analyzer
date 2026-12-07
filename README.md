# LangGraph Sentiment Analyzer

An interactive review sentiment analysis web application built with **LangGraph**, **Google Gemini** (`langchain-google-genai`), **Pydantic**, and **Streamlit**.

## Features
- **LangGraph State Workflow:** Runs a clean graph (`START -> analyze_sentiment -> END`).
- **Structured Outputs:** Uses Pydantic schemas for structured sentiment classification (`Positive`, `Neutral`, `Negative`).
- **Interactive Streamlit UI:** Enter any review or test sample text and view instant results.
- **Secret Management:** Reads `GOOGLE_API_KEY` from environment variables or Streamlit Secrets.

## Project Structure
```text
langgraph-sentiment-analyzer/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md