# Invoice Extraction Validator UI

This Streamlit interface wraps your existing `extractor.py` without changing its extraction logic.

## Folder setup

Keep these files together:

- `app.py` (included)
- `extractor.py` (your existing invoice extractor code)
- `requirements-ui.txt` (included)

## Install

Open PowerShell in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-ui.txt
```

Your extractor uses Ollama. Make sure Ollama is running and the model configured in `OLLAMA_MODEL` is installed. By default, the extractor expects `llama3.2`:

```powershell
ollama pull llama3.2
```

If you use a different installed model, set it before launching, for example:

```powershell
$env:OLLAMA_MODEL = "qwen2.5:7b"
```

## Run

```powershell
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Screen layout

- Left panel: extracted JSON, including evidence snippets because the UI calls `extract(..., verbose=True)`.
- Right panel: embedded preview of the uploaded PDF.
- Top: extraction confidence, review status, line-item count, and validation issues.
- Download JSON: saves the extracted result.

The UI accepts one PDF at a time and enforces the extractor's 30 MB limit. It does not change the extractor's confidence or approval logic.
