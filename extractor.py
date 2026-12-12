import json
import os
import re
import time
import ollama

os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"
from unstructured.partition.auto import partition

total_start = time.perf_counter()

# Paths
pdf_path = r"S:\Invoice\WO-105-A_invoice.pdf"
txt_output_path = r"S:\Invoice\WO-800074_extracted.txt"
json_output_path = r"S:\Invoice\WO-800074_dynamic.json"

# ---------------------------------------------------------
# Stage 1: Extract Raw Text via Unstructured
# ---------------------------------------------------------
stage1_start = time.perf_counter()

elements = partition(filename=pdf_path, strategy="fast")
extracted_text = "\n".join(
    [f"[{el.category}] {el.text.strip()}" for el in elements if el.text.strip()]
)

with open(txt_output_path, "w", encoding="utf-8") as f:
    f.write(extracted_text)

stage1_duration = time.perf_counter() - stage1_start

# ---------------------------------------------------------
# Stage 2: Convert Extracted Text to Grounded JSON via Ollama
# ---------------------------------------------------------
stage2_start = time.perf_counter()

system_prompt = """
You are a strict, literal document-to-JSON extractor. Map ONLY the text explicitly present in the input document into JSON.

RULES:
1. Extract ONLY facts, numbers, dates, and labels literally written in the text.
2. NEVER guess, calculate, or invent missing fields.
3. Copy values verbatim without rewording or altering numbers/codes.
4. Create clean camelCase keys based on the labels and sections present in the text.
4b) check the extracted text carefully check unit rate amount clearly because they are the key
dont forget anything add all that is useful
5. Output ONLY valid JSON.
"""

response = ollama.chat(
    model="llama3.2",  # Switch to "qwen2.5:7b" if pulled for higher accuracy
    messages=[
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Convert ONLY the exact data below into JSON:\n\n<<<DOCUMENT>>>\n{extracted_text}\n<<<END>>>",
        },
    ],
    format="json",
    options={
        "temperature": 0.0,
        "top_p": 0.1,
        "repeat_penalty": 1.1,
    },
)

dynamic_json = json.loads(response.message.content)

with open(json_output_path, "w", encoding="utf-8") as f:
    json.dump(dynamic_json, f, indent=2)

stage2_duration = time.perf_counter() - stage2_start
total_duration = time.perf_counter() - total_start

# ---------------------------------------------------------
# Stage 3: Verify Every Value Exists in Extracted Text
# ---------------------------------------------------------
def find_ungrounded_values(data, source_text, path="root"):
    warnings = []
    normalized_source = re.sub(r"\s+", " ", source_text).lower()
    if isinstance(data, dict):
        for k, v in data.items():
            warnings.extend(find_ungrounded_values(v, source_text, f"{path}.{k}"))
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            warnings.extend(find_ungrounded_values(item, source_text, f"{path}[{idx}]"))
    elif isinstance(data, (str, int, float)) and not isinstance(data, bool):
        val_str = str(data).strip().lower()
        clean_num = val_str.rstrip("0").rstrip(".") if "." in val_str else val_str
        if val_str not in normalized_source and clean_num not in normalized_source:
            warnings.append(f"  [!] Not found verbatim at {path}: '{data}'")
    return warnings

warnings = find_ungrounded_values(dynamic_json, extracted_text)

# ---------------------------------------------------------
# Output Both Extracted Text & JSON + Timings
# ---------------------------------------------------------
print("==================== 1. EXTRACTED TEXT ====================")
print(extracted_text)

print("\n==================== 2. GENERATED JSON ====================")
print(json.dumps(dynamic_json, indent=2))

print("\n==================== 3. AUDIT & TIMING ====================")
if warnings:
    print("Grounding Warnings (Potential Hallucinations):")
    for w in warnings:
        print(w)
else:
    print("Grounding Audit: PASS (All values match extracted text)")

print(f"\nSaved Text : {txt_output_path}")
print(f"Saved JSON : {json_output_path}")
print(f"Stage 1 (Unstructured): {stage1_duration:.3f}s")
print(f"Stage 2 (Ollama JSON) : {stage2_duration:.3f}s")
print(f"Total Time            : {total_duration:.3f}s")
