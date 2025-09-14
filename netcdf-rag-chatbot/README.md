# NetCDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for exploring NetCDF scientific datasets using Google Gemini API.

## Features

- 📊 Process NetCDF files and extract metadata
- 🔍 Vector-based similarity search
- 🤖 Gemini-powered conversational AI
- 💬 User-friendly Gradio interface
- 📁 Source attribution for answers

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add your Gemini API key to `.env`:
```bash
GEMINI_API_KEY=your_api_key_here
```

3. Place your NetCDF files in `data/netcdf_files/`

4. Run the application:
```bash
python main.py
```

## Usage

Ask questions like:
- "What variables are in my dataset?"
- "Describe the temperature variable"
- "What are the file dimensions?"
- "Show me global attributes"
