# 🌟 Internship Feedback Sentiment Analysis
An AI-powered sentiment analysis tool that classifies internship feedback as Positive 😊 or Negative 😞 using DistilBERT.
The project includes a beautiful and interactive Gradio interface for real-time feedback evaluation.

---

# 📌 Features
- State-of-the-art NLP using DistilBERT from HuggingFace Transformers.
- Interactive Gradio UI with a clean, centered, and engaging design.
- Confidence score for predictions.
- Works entirely offline after downloading the model.
- Easy to customize and extend.

---

# 📂 Project Structure
📁 Internship-Feedback-Sentiment-Analysis
│
├── 📄 app.py                     # Main Gradio app
├── 📄 requirements.txt           # Python dependencies
├── 📄 README.md                  # Project documentation
├── 📁 distilbert_sentiment_model # Saved DistilBERT model + tokenizer
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   ├── vocab.txt
│
└── 📄 Analysics_Model.ipynb      # Model training notebook

---

# 🚀 Installation & Setup
- 1️⃣ Clone the repository
git clone https://github.com/your-username/Internship-Feedback-Sentiment-Analysis.git
cd Internship-Feedback-Sentiment-Analysis
- 2️⃣ Create and activate a virtual environment
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
- 3️⃣ Install dependencies
pip install -r requirements.txt

---

# 💾 Model Setup
If you already have the trained model in distilbert_sentiment_model/, skip this step.
Otherwise, train and save the model using the provided notebook:
Command: jupyter notebook Analysics_Model.ipynb

At the end, ensure the model is saved as:

distilbert_sentiment_model/
    ├── config.json
    ├── pytorch_model.bin
    ├── tokenizer_config.json
    ├── vocab.txt

---

# ▶️ Run the Gradio App

python app.py
Then, open your browser and go to:

http://127.0.0.1:7860
# 🎯 How It Works
1. User enters internship feedback in the text box.
2. The model processes it using DistilBERT fine-tuned for sentiment classification.
3. The app displays:
  - Predicted sentiment (Positive / Negative)
  - Confidence score (percentage)
  - Emoji for quick visual interpretation.

---

# 🖥 Example
Input:

I learned so much during my internship, and my mentor was very supportive.
Output:
Prediction: Positive 😊
Confidence: 97.45%

---

# 📦 Requirements
Your requirements.txt should look like:
- gradio
- transformers
- torch
- scikit-learn
- pandas
- numpy

---

# 📌 Future Improvements
- Add Neutral sentiment category.
- Support multilingual feedback analysis.
- Deploy on HuggingFace Spaces or Streamlit Cloud.
- Include charts for dataset insights.

---
# 📜 License
This project is licensed under the MIT License - you are free to use, modify, and distribute it.

---

# Auther
- Hamad Ali
- @Internee.pK

