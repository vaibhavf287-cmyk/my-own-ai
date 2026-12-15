import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

app = FastAPI()

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
model_path = hf_hub_download(repo_id=repo, filename="onnx/model_q4.onnx")
tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")

session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
tokenizer = Tokenizer.from_file(tok_path)

@app.get("/")
def home():
    return {"status": "My Personal Ultra-Light ONNX AI is Live!"}

@app.get("/ask")
def ask_ai(q: str):
    prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = tokenizer.encode(prompt).ids
    
    for _ in range(120):
        ids_np = np.array([input_ids], dtype=np.int64)
        mask_np = np.ones_like(ids_np, dtype=np.int64)
        pos_np = np.arange(ids_np.shape[1], dtype=np.int64)[None, :]
        
        inputs = {"input_ids": ids_np, "attention_mask": mask_np}
        input_names = [i.name for i in session.get_inputs()]
        if "position_ids" in input_names:
            inputs["position_ids"] = pos_np
            
        outputs = session.run(None, inputs)
        next_token = int(np.argmax(outputs[0][0, -1, :]))
        if next_token == tokenizer.token_to_id("<|im_end|>"):
            break
        input_ids.append(next_token)
        
    full_text = tokenizer.decode(input_ids)
    reply = full_text.split("<|im_start|>assistant\n")[-1].strip()
    return {"reply": reply}
