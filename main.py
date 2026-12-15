from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

# यह आपका खुद का हल्का और सुपर-फास्ट AI मॉडल है (सिर्फ 270MB, फ्री सर्वर पर कभी क्रैश नहीं होगा)
pipe = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-135M-Instruct", device="cpu")

@app.get("/")
def home():
    return {"status": "My Personal Unlimited AI is Live!"}

@app.get("/ask")
def ask_ai(q: str):
    messages = [{"role": "user", "content": q}]
    output = pipe(messages, max_new_tokens=200)
    reply = output[0]["generated_text"][-1]["content"]
    return {"reply": reply}
  
