from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
from sklearn.model_selection import train_test_split
import sklearn_crfsuite

# -------------- Data Preparation (Full Dataset) ----------------

df = pd.read_csv(r"C:\Users\Mayur\Documents\PS\ner_dataset.csv", encoding='latin1')
df = df.dropna(subset=['Word', 'Tag'])
df = df.drop_duplicates(subset=['Sentence #', 'Word', 'Tag'])

def is_valid_tag(tag):
    if tag == 'O':
        return True
    return tag.startswith('B-') or tag.startswith('I-')

df.loc[~df['Tag'].apply(is_valid_tag), 'Tag'] = 'O'
df['Word'] = df['Word'].str.strip()

sentence_word_counts = df.groupby('Sentence #')['Word'].count()
sentence_tag_counts = df.groupby('Sentence #')['Tag'].count()
mismatch_sentences = sentence_word_counts[sentence_word_counts != sentence_tag_counts].index.tolist()
df = df[~df['Sentence #'].isin(mismatch_sentences)]

# Group words and tags by sentence
sentences = df.groupby('Sentence #')['Word'].apply(list).values
tags = df.groupby('Sentence #')['Tag'].apply(list).values

# Train-test split
sentences_train, sentences_test, tags_train, tags_test = train_test_split(
    sentences, tags, test_size=0.2, random_state=42)

# ---------------- Feature Extraction for CRF ----------------

def word2features(sent, i):
    word = sent[i]
    features = {
        'word.lower()': word.lower(),
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
    }
    if i > 0:
        prev_word = sent[i-1]
        features.update({
            '-1:word.lower()': prev_word.lower(),
            '-1:word.istitle()': prev_word.istitle(),
            '-1:word.isupper()': prev_word.isupper(),
        })
    else:
        features['BOS'] = True
    if i < len(sent)-1:
        next_word = sent[i+1]
        features.update({
            '+1:word.lower()': next_word.lower(),
            '+1:word.istitle()': next_word.istitle(),
            '+1:word.isupper()': next_word.isupper(),
        })
    else:
        features['EOS'] = True
    return features

def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]

# Prepare training features and labels
X_train = [sent2features(s) for s in sentences_train]
y_train = tags_train

# Prepare test features and labels
X_test = [sent2features(s) for s in sentences_test]
y_test = tags_test

# -------------- Train CRF Model ----------------------

crf = sklearn_crfsuite.CRF(
    algorithm='lbfgs',
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True,
)
crf.fit(X_train, y_train)

# -------------- FastAPI REST API ----------------------

app = FastAPI()

class NERRequest(BaseModel):
    sentence: List[str]

class NERResponse(BaseModel):
    tokens: List[str]
    tags: List[str]

def extract_features(sentence):
    return [word2features(sentence, i) for i in range(len(sentence))]

@app.post("/predict", response_model=NERResponse)
def predict_ner(request: NERRequest):
    sentence = request.sentence
    features = extract_features(sentence)
    pred_tags = crf.predict([features])[0]
    return NERResponse(tokens=sentence, tags=pred_tags)

# -------------- Run for Testing --------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
