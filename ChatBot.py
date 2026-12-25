import ollama
import gradio as gr

MODEL_NAME = "qwen2.5:7b"  # Change to "qwen2.5:3b" if you want faster speed

def chat_with_qwen(message, history):
    # Format conversation history so Qwen remembers context
    messages = [{"role": "system", "content": "You are a helpful, concise AI assistant."}]
    
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    
    messages.append({"role": "user", "content": message})

    # Stream the response word-by-word from your local Ollama server
    stream = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
    )

    partial_response = ""
    for chunk in stream:
        partial_response += chunk["message"]["content"]
        yield partial_response

# Launch a local ChatGPT-style web interface
demo = gr.ChatInterface(
    fn=chat_with_qwen,
    title="Local Qwen 2.5 Chatbot (Offline)",
    description="Running locally on your RTX 3050 + 24GB RAM via Ollama.",
)

if __name__ == "__main__":
    demo.launch()
