import json
import os
import ollama

os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"
from unstructured.partition.auto import partition

# 1. Extract text and structure locally with Unstructured
pdf_path = r"S:\Invoice\WO-800074_with_email.pdf"
elements = partition(filename=pdf_path, strategy="fast")

# Preserve element types (Title, Table, NarrativeText) so the LLM sees document hierarchy
structured_text = "\n".join(
    [f"[{el.category}] {el.text.strip()}" for el in elements if el.text.strip()]
)

# 2. Let Ollama dynamically create JSON keys based on the document's content
system_prompt = """
You are a dynamic document-to-JSON parser. Analyze the extracted document text and construct a clean, logical JSON object representing ALL information present in the document.

Rules:
1. Dynamically create descriptive camelCase keys based on the labels and sections found in the text (e.g., invoiceNumber, vendor, lineItems, taxDetails, customFields).
2. Group related fields into nested objects (e.g., sender/vendor details, recipient/billTo details) and repeating rows into arrays of objects.
3. Preserve exact numbers, dates, codes, and currencies as appropriate JSON types (numbers, booleans, strings, arrays, objects).
4. Do NOT invent missing fields, and do NOT drop any extra or unfamiliar fields present in the document.
5. Return ONLY valid JSON.
"""

response = ollama.chat(
    model="llama3.2",  # Replace with your local Ollama model
    messages=[
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Convert this extracted document into a structured JSON object:\n\n{structured_text}",
        },
    ],
    format="json",  # Guarantees valid JSON without enforcing fixed keys
    options={"temperature": 0},
)

# 3. Parse and save the dynamically generated JSON
dynamic_json = json.loads(response.message.content)

output_path = r"S:\Invoice\INV-2026-00074_dynamic.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(dynamic_json, f, indent=2)

print(json.dumps(dynamic_json, indent=2))
