from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

app = FastAPI()

# सिर्फ 105MB की हल्की AI मॉडल फाइल डाउनलोड होगी (RAM में सिर्फ ~200MB लेगी)
model_path = hf_hub_download(
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct-GGUF",
    filename="smollm2-135m-instruct-q4_k_m.gguf"
)

llm = Llama(model_path=model_path, n_ctx=512, n_threads=2)

@app.get("/")
def home():
    return {"status": "My Personal Ultra-Light AI is Live!"}

@app.get("/ask")
def ask_ai(q: str):
    response = llm.create_chat_completion(
        messages=[{"role": "user", "content": q}],
        max_tokens=150
    )
    reply = response["choices"][0]["message"]["content"]
    return {"reply": reply}
