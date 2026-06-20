import os
import tempfile
import soundfile as sf
import numpy as np
import requests
import gradio as gr
from gtts import gTTS

GROQ_API_KEY = "your_api_key_here"
BASE_URL = "https://api.groq.com/openai/v1"
headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

conversation = [{"role": "system", "content": "You are BaxtGPT, a helpful and intelligent Pakistani AI assistant."}]


def transcribe_audio(audio):
    try:
        if isinstance(audio, tuple):
            sr, data = audio
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            sf.write(tmp.name, data, sr)
            audio_path = tmp.name
        else:
            audio_path = audio
        with open(audio_path, "rb") as f:
            files = {"file": f}
            data = {"model": "whisper-large-v3-turbo"}
            r = requests.post(f"{BASE_URL}/audio/transcriptions", headers=headers, data=data, files=files)
        if r.status_code != 200:
            return f"STT Error: {r.text}"
        text = r.json().get("text", "").strip()
        return text if text else "No speech detected."
    except Exception as e:
        return f"STT Exception: {e}"


def ask_llm(user_text):
    try:
        conversation.append({"role": "user", "content": user_text})
        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": conversation,
            "max_completion_tokens": 512,
            "temperature": 0.6
        }
        r = requests.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload)
        if r.status_code != 200:
            return f"Chat Error: {r.text}"
        reply = r.json()["choices"][0]["message"]["content"]
        conversation.append({"role": "assistant", "content": reply})
        return reply
    except Exception as e:
        return f"LLM Exception: {e}"


def text_to_speech(text):
    try:
        tts = gTTS(text)
        output_path = os.path.join(tempfile.gettempdir(), "baxtgpt_reply.mp3")
        tts.save(output_path)
        return output_path, None
    except Exception as e:
        return None, f"TTS Exception: {e}"


def handle_audio(audio):
    text = transcribe_audio(audio)
    if "Error" in text or "Exception" in text:
        return text, None
    reply = ask_llm(text)
    if "Error" in reply or "Exception" in reply:
        return reply, None
    audio_path, err = text_to_speech(reply)
    if err:
        return f"{reply}\n\n{err}", None
    return reply, audio_path


demo = gr.Interface(
    fn=handle_audio,
    inputs=gr.Audio(label="Speak Now (upload or record)"),
    outputs=[
        gr.Textbox(label="BaxtGPT Response", lines=10),
        gr.Audio(label="AI Voice Reply")
    ],
    title="BaxtGPT - Voice AI Assistant",
    description="A free AI voice assistant for Pakistan using Groq + gTTS."
)

if __name__ == "__main__":
    demo.launch()
