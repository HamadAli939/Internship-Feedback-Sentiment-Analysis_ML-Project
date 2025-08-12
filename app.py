import gradio as gr
import joblib
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import pandas as pd

# ===== Load model and tokenizer =====
model_path = "./distilbert_sentiment_model"
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

# Label mapping
label_map = {0: "Negative", 1: "Positive"}

# ===== Prediction function =====
def predict_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some feedback text.", pd.DataFrame()

    # Tokenize & predict
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).numpy()[0]

    pred_label = label_map[int(probs.argmax())]
    confidence = round(float(probs.max()) * 100, 2)
    emoji = "😊" if pred_label == "Positive" else "☹️"

    # Create a nice result text
    result_text = f"<div style='font-size:20px; padding:10px; background-color:#f9f9f9; border-radius:10px;'>\
                    {emoji} <b>{pred_label}</b><br>\
                    <span style='color:gray;'>Confidence: {confidence}%</span></div>"

    # Prepare confidence scores for bar chart
    df = pd.DataFrame({
        "Sentiment": [label_map[0], label_map[1]],
        "Confidence": [float(probs[0]) * 100, float(probs[1]) * 100]
    })

    return result_text, df

# ===== Create Gradio Interface =====
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="green")) as demo:
    gr.HTML("<h1 style='text-align:center;'>📊 Internship Feedback Sentiment Analysis</h1>")
    gr.HTML("<p style='text-align:center; color:gray;'>Analyze internship feedback to see if it's positive or negative — with confidence scores.</p>")

    with gr.Row():
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                label="✍️ Enter feedback",
                placeholder="Example: 'The internship was excellent and I learned a lot!'",
                lines=3
            )
            examples = gr.Examples(
                examples=[
                    ["The internship was excellent and I learned so much."],
                    ["The training was disorganized and confusing."],
                    ["I had a great mentor and the work was engaging."],
                    ["There was little guidance and unclear instructions."]
                ],
                inputs=text_input
            )
            submit_btn = gr.Button("🚀 Predict Sentiment", variant="primary", scale=1)

        with gr.Column(scale=1):
            output_label = gr.HTML(label="Prediction Result")
            output_chart = gr.BarPlot(
                label="Confidence Scores",
                x="Sentiment",
                y="Confidence",
                color="Sentiment",
                y_lim=(0, 100),
                tooltip=["Sentiment", "Confidence"]
            )

    submit_btn.click(fn=predict_sentiment, inputs=text_input, outputs=[output_label, output_chart])

# Run app
if __name__ == "__main__":
    demo.launch()
