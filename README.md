# rag-pdf-chat

Ask questions about a PDF from your terminal. Chunking, embedding, and search all run on your machine with FAISS. Only the final answer step goes over the network.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your OpenRouter key in it
```

## Use

```bash
python ingest.py --pdf data/your.pdf    # build the index once
python app.py                           # ask questions
```

Ingest does nothing if an index already exists. Pass `--force` to rebuild it after you swap the PDF. In the chat loop, type `quit` to leave.

## How it works

`ingest.py` pulls text out of the PDF with PyMuPDF, cuts it into 500-character chunks that overlap by 100 characters, embeds each chunk with `all-MiniLM-L6-v2`, and writes a FAISS `IndexFlatL2` plus a pickle of the chunks into `storage/`. The first run downloads the embedding model.

`app.py` embeds your question, takes the 5 nearest chunks, and sends them as context to an OpenRouter model. The system prompt tells the model to answer from that context alone and to say it doesn't know otherwise. Set `RAG_DEBUG=1` to print each retrieved chunk with its distance.

## Configuration

Keys in `.env`:

- `OPENROUTER_API_KEY` is required.
- `OPENROUTER_MODEL` defaults to `openai/gpt-4.1-mini`.
- `PDF_PATH` is the fallback when you run `ingest.py` without `--pdf`.

## Limits

One PDF per index. Chunk boundaries land wherever 500 characters end, so they cut through sentences. Answers cite nothing, so check them against the source when it matters. `data/` and `storage/` stay out of git, so a fresh clone needs its own PDF and its own ingest run.
