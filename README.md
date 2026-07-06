# NexaBot AI – Multi-Document RAG Chatbot

NexaBot AI is an AI-powered chatbot built with Streamlit, Gemini API, ChromaDB, and Sentence Transformers. It supports normal AI conversations as well as document-based question answering using Retrieval-Augmented Generation.

The chatbot allows users to upload multiple PDF or TXT files, process them into searchable chunks, and ask questions based on the uploaded documents.

Live Demo: https://nexabot-ai-e2j3gaycppyo5wewceiugx.streamlit.app/
## Features

- Conversational AI chatbot
- Multi-document PDF and TXT upload
- Retrieval-Augmented Generation
- Document-based question answering
- ChromaDB vector storage
- Sentence Transformers embeddings
- Gemini API response generation
- Multiple chat modes
- Multi-language response support
- Chat history management
- Model selection option
- Clean Streamlit user interface

## Chat Modes

NexaBot AI includes different chat modes:

- General Assistant
- Study Helper
- Code Helper
- Writing Assistant

## Supported Response Languages

The chatbot supports responses in:

- English
- French
- Spanish
- Arabic
- Portuguese

## How RAG Works

The document RAG system works in the following way:

1. User uploads one or more PDF or TXT files.
2. The app extracts text from the uploaded documents.
3. The extracted text is divided into smaller chunks.
4. Sentence Transformers convert the chunks into embeddings.
5. ChromaDB stores the document chunks as vectors.
6. When the user asks a question, the app retrieves the most relevant chunks.
7. Gemini generates an answer using the retrieved document context.

## Tech Stack

- Python
- Streamlit
- Gemini API
- ChromaDB
- Sentence Transformers
- PyPDF
- RAG
- Vector Search

## Project Structure

```text
Nexabot AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── secrets.toml
