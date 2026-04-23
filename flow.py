from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pickle
import os

app = Flask(__name__)
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    path = os.path.join(BASE, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    print(f"Warning: {filename} not found.")
    return None

# All 14 models requested: (model_name, label, vectorizer_name)
MODELS_INFO = [
    ('age_hate_speech_model.pkl', 'Age', 'age_hate_speech_vectorizer.pkl'),
    ('cyberbullying_hate_speech_model.pkl', 'Cyberbullying', 'cyberbullying_hate_speech_vectorizer.pkl'),
    ('disability_hate_speech_model.pkl', 'Disability', 'disability_hate_speech_vectorizer.pkl'),
    ('gender_hate_speech_model.pkl', 'Gender', 'gender_hate_speech_vectorizer.pkl'),
    ('hate_speech_model.pkl', 'Ethnic/Race', 'hate_speech_vectorizer.pkl'),
    ('hateful_memes_model.pkl', 'Memes', 'hateful_memes_vectorizer.pkl'),
    ('hatexplain_model.pkl', 'Religion', 'hatexplain_vectorizer.pkl'),
    ('nationality_hate_speech_model.pkl', 'Nationality', 'nationality_hate_speech_vectorizer.pkl'),
    ('political_hate_speech_model.pkl', 'Political', 'political_hate_speech_vectorizer.pkl'),
    ('social_economic_hate_speech_model.pkl', 'Socio-economic', 'social_economic_hate_speech_vectorizer.pkl'),
    ('terrorism_hate_speech_model.pkl', 'Terrorism', 'terrorism_hate_speech_vectorizer.pkl'),
    ('text_model.pkl', 'Sexual', 'textvectorizer.pkl'),
    ('url_data.pkl', 'URL', 'vec_url.pkl'),
    ('email_data.pkl', 'Email', 'vector_email.pkl'),
]

MODELS = []
for m_name, label, v_name in MODELS_INFO:
    model = load(m_name)
    vectorizer = load(v_name)
    if model and vectorizer:
        MODELS.append((label, model, vectorizer))

print(f"Loaded {len(MODELS)} out of {len(MODELS_INFO)} model pairs.")

@app.route('/')
def home():
    try:
        with open(os.path.join(BASE, 'show.html'), 'r', encoding='utf-8') as f:
            return render_template_string(f.read())
    except FileNotFoundError:
        return "show.html not found.", 404

import re

@app.route('/predict/all', methods=['POST'])
def predict_all():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    text = data['text']
    
    # Extract emails and URLs
    emails = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    urls = re.findall(r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+|www\.[-\w.]+', text)
    
    flagged_categories = []
    total_successful_models = 0
    
    for label, model, vectorizer in MODELS:
        try:
            inputs_to_check = [text]
            
            # Use extracted elements for specific models if available
            if label == 'Email' and emails:
                inputs_to_check = emails
            elif label == 'URL' and urls:
                inputs_to_check = urls

            is_flagged = False
            
            for inp in inputs_to_check:
                vec = vectorizer.transform([inp])
                pred = model.predict(vec)[0]
                
                pred_str = str(pred).lower()
                
                # Check for standard hate/spam indicators
                if pred_str in ['1', 'hate', 'spam', 'toxic', 'flagged', 'abusive', 'malicious', 'hate_speech']:
                    is_flagged = True
                    break

            total_successful_models += 1
            if is_flagged:
                flagged_categories.append(label)
        except Exception as e:
            print(f"Model {label} failed on input: {e}")
            pass

    if total_successful_models == 0:
        return jsonify({'error': 'All models failed to process the text.'}), 500

    # Majority vote: flagged if more than half the models say hate
    is_hate = len(flagged_categories) > (total_successful_models / 2)

    return jsonify({
        'result': 'Hate' if is_hate else 'Not Hate',
        'is_hate': is_hate,
        'flagged_categories': flagged_categories,
        'total_models': total_successful_models,
        'flagged_count': len(flagged_categories)
    })

if __name__ == '__main__':
    # Running on 5002 to avoid conflicts with app.py or show_app.py
    app.run(debug=True, port=5002)
