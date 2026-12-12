import json
import os
from typing import List, Optional
from pydantic import BaseModel, Field
import ollama
from jsonschema import validate

os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"
from unstructured.partition.auto import partition

# ---------------------------------------------------------
# 1. Define Pydantic Models
# ---------------------------------------------------------
class Vendor(BaseModel):
    id: Optional[str] = None
    name: str
    taxId: Optional[str] = None

class BillTo(BaseModel):
    name: str
    site: Optional[str] = None
    siteCode: Optional[str] = None

class LineItem(BaseModel):
    serviceCode: Optional[str] = None
    description: str
    quantity: float = Field(ge=0)
    unitRate: Optional[float] = Field(default=None, ge=0)
    amount: float = Field(ge=0)

class Metadata(BaseModel):
    isSynthetic: Optional[bool] = None
    isPayable: Optional[bool] = None
    ocrConfidence: Optional[float] = Field(default=None, ge=0, le=1)

class ServiceInvoice(BaseModel):
    invoiceNumber: str
    invoiceDate: str
    workOrderReference: str
    vendor: Vendor
    billTo: BillTo
    currency: str = "USD"
    lineItems: List[LineItem]
    totalAmount: float = Field(ge=0)
    completionNotes: Optional[str] = None
    technician: Optional[str] = None
    receivedAt: Optional[str] = None
    metadata: Optional[Metadata] = None

# ---------------------------------------------------------
# 2. Extract Text Locally with Unstructured
# ---------------------------------------------------------
pdf_path = r"S:\Invoice\WO-800074_with_email.pdf"
elements = partition(filename=pdf_path, strategy="fast")
raw_invoice_text = "\n".join([el.text for el in elements if el.text.strip()])

# ---------------------------------------------------------
# 3. Map Extracted Text via Local Ollama
# ---------------------------------------------------------
response = ollama.chat(
    model="qwen3:4b",  # Keep whichever model name worked for you
    messages=[
        {
            "role": "system",
            "content": (
                "Extract invoice fields accurately into the required JSON schema. "
                "Format invoiceDate as YYYY-MM-DD and ensure workOrderReference matches WO-<digits>."
            ),
        },
        {
            "role": "user",
            "content": f"Extract the ServiceInvoice JSON from this invoice text:\n\n{raw_invoice_text}",
        },
    ],
    format=ServiceInvoice.model_json_schema(),
    options={"temperature": 0},
)

invoice_obj = ServiceInvoice.model_validate_json(response.message.content)
final_json = invoice_obj.model_dump(exclude_none=True)

# ---------------------------------------------------------
# 4. Validate Directly Against Your Embedded JSON Schema
# ---------------------------------------------------------
target_schema = {
    "$schema": "https://json-schema.org",
    "$id": "https://bank.example",
    "title": "ServiceInvoice",
    "type": "object",
    "required": ["invoiceNumber", "invoiceDate", "workOrderReference", "vendor", "billTo", "lineItems", "totalAmount"],
    "properties": {
        "invoiceNumber": {"type": "string"},
        "invoiceDate": {"type": "string", "format": "date"},
        "workOrderReference": {"type": "string", "pattern": "^WO-\\d+$"},
        "vendor": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "id": {"type": "string"},
                "name": {"type": "string"},
                "taxId": {"type": "string"},
            },
        },
        "billTo": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string"},
                "site": {"type": "string"},
                "siteCode": {"type": "string"},
            },
        },
        "currency": {"type": "string", "default": "USD"},
        "lineItems": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["description", "quantity", "amount"],
                "properties": {
                    "serviceCode": {"type": "string"},
                    "description": {"type": "string"},
                    "quantity": {"type": "number", "minimum": 0},
                    "unitRate": {"type": ["number", "null"], "minimum": 0},
                    "amount": {"type": "number", "minimum": 0},
                },
            },
        },
        "totalAmount": {"type": "number", "minimum": 0},
        "completionNotes": {"type": "string"},
        "technician": {"type": "string"},
        "receivedAt": {"type": "string", "format": "date-time"},
        "metadata": {
            "type": "object",
            "properties": {
                "isSynthetic": {"type": "boolean"},
                "isPayable": {"type": "boolean"},
                "ocrConfidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
    },
    "additionalProperties": False,
}

validate(instance=final_json, schema=target_schema)

output_path = r"S:\Invoice\INV-2026-00074_structured.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_json, f, indent=2)

print(json.dumps(final_json, indent=2))
