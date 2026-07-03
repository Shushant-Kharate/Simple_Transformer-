import os
import sys
import torch
import gradio as gr

# Windows Python 3.8+ DLL search path fix for ROOT
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r"C:\root\bin")

# Append ROOT python paths to the end of sys.path to avoid shadowing standard library modules
if r"C:\root\bin" not in sys.path:
    sys.path.append(r"C:\root\bin")
if r"C:\root\bin\cppyy" not in sys.path:
    sys.path.append(r"C:\root\bin\cppyy")

from src.inference.predict_sentence import predict_sentence

# Custom CSS for high-quality dark themed aesthetics
CSS = """
body {
    background-color: #0b0f19;
    color: #f1f5f9;
}
.gradio-container {
    background: radial-gradient(circle at top left, #111827, #0b0f19) !important;
    border-radius: 16px;
    padding: 30px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    border: 1px solid #1e293b;
    max-width: 900px;
    margin: 40px auto !important;
}
#title-container {
    text-align: center;
    margin-bottom: 30px;
}
#title-container h1 {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #3b82f6, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}
#title-container p {
    color: #94a3b8;
    font-size: 1.1rem;
}
.input-box textarea, .output-box textarea {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 1.1rem !important;
}
.submit-btn {
    background: linear-gradient(135deg, #4f46e5, #2563eb) !important;
    color: white !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.4) !important;
}
.submit-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.6) !important;
}
"""

def ui_predict(shuffled_sentence: str) -> str:
    """Interface wrapper with basic safety checks."""
    if not shuffled_sentence.strip():
        return "Please enter a shuffled sentence to reconstruct."
    try:
        return predict_sentence(shuffled_sentence)
    except Exception as e:
        return f"Error during reconstruction: {e}"

# Build Gradio Block Interface
with gr.Blocks() as demo:
    with gr.Group(elem_id="title-container"):
        gr.Markdown("# 🌀 Sentence Reconstruction Transformer")
        gr.Markdown(
            "Enter a shuffled bag of words, and our trained Encoder-Decoder Transformer will "
            "re-assemble them into a coherent, grammatically correct English sentence."
        )
        
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label="Shuffled Sentence Input",
                placeholder="e.g. reading she is book a",
                lines=3,
                elem_classes=["input-box"]
            )
            submit_btn = gr.Button("Reconstruct Sentence", elem_classes=["submit-btn"])
            
        with gr.Column():
            output_text = gr.Textbox(
                label="Reconstructed Output",
                placeholder="The model's grammatical reconstruction will appear here...",
                lines=3,
                interactive=False,
                elem_classes=["output-box"]
            )
            
    # Connect button click
    submit_btn.click(
        fn=ui_predict,
        inputs=input_text,
        outputs=output_text
    )
    
    # Enter key behavior
    input_text.submit(
        fn=ui_predict,
        inputs=input_text,
        outputs=output_text
    )
    
    # Pre-filled Examples
    gr.Examples(
        examples=[
            ["reading she is book a"],
            ["park children the in playing are"],
            ["football friends playing are my"],
            ["the cat on mat sat the"],
            ["in the lob sters life are blue"]
        ],
        inputs=input_text,
        label="Click an example to test the model:"
    )

if __name__ == "__main__":
    # Launch on local server
    demo.launch(
        server_name="127.0.0.1", 
        server_port=7860,
        css=CSS,
        theme=gr.themes.Default()
    )
