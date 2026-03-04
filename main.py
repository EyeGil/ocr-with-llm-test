import torch
import json
import time
from paddleocr import PaddleOCR
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------
# 1. OCR
# ---------------------------

ocr = PaddleOCR(use_textline_orientation=True, lang="id")

image_path = "D:\\project\\_PYTHON\\ocr-with-llm-test\\unnamed.jpg"

result = ocr.ocr(image_path)

# Flatten OCR result into text
ocr_text_lines = []
for line in result[0]:
    ocr_text_lines.append(line[1][0])

ocr_text = "\n".join(ocr_text_lines)

print("\n=== RAW OCR TEXT ===")
print(ocr_text)


# ---------------------------
# 2. Load LLM (4-bit)
# ---------------------------

model_id = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    load_in_4bit=True,
    device_map="auto"
)

# ---------------------------
# 3. Prompt
# ---------------------------

prompt = f"""
You are an information extraction system.

Extract KTP fields from the OCR text below.

Return ONLY valid JSON.
Do NOT explain.
If a field is missing, use null.

Expected format:

{{
  "nik": "",
  "nama": "",
  "tempat_tgl_lahir": "",
  "jenis_kelamin": "",
  "alamat": "",
  "rt_rw": "",
  "kel_desa": "",
  "kecamatan": "",
  "agama": "",
  "status_perkawinan": "",
  "pekerjaan": "",
  "kewarganegaraan": "",
  "berlaku_hingga": ""
}}

OCR TEXT:
{ocr_text}
"""

# ---------------------------
# 4. Generate
# ---------------------------

inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

if DEVICE == "cuda":
    torch.cuda.synchronize()

start_time = time.time()

outputs = model.generate(
    **inputs,
    max_new_tokens=400,
    do_sample=False
)

if DEVICE == "cuda":
    torch.cuda.synchronize()

end_time = time.time()

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\n=== RAW LLM OUTPUT ===")
print(response)

print(f"\n⏱️ Inference time: {end_time - start_time:.2f} sec")
print(f"CUDA enabled: {DEVICE == 'cuda'}")

# ---------------------------
# 5. Safe JSON Parse
# ---------------------------

try:
    # Sometimes model repeats prompt → extract JSON part only
    json_start = response.find("{")
    json_end = response.rfind("}") + 1
    clean_json = response[json_start:json_end]

    parsed = json.loads(clean_json)

    print("\n=== PARSED JSON ===")
    print(json.dumps(parsed, indent=2))

except Exception as e:
    print("\n❌ Failed to parse JSON:", e)