import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import string
import os

class SpamClassifier:
    def __init__(self, data_path='data/emails.csv'):
        self.data_path = data_path
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = MultinomialNB()
        self.stop_words = set()
        self._prepare_nltk()
        
        if os.path.exists(self.data_path):
            self.train()
        else:
            print(f"Warning: Data file not found at {self.data_path}. Model not trained.")

    def _prepare_nltk(self):
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('tokenizers/punkt_tab/english/')
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('punkt')
            nltk.download('punkt_tab/english/')
            nltk.download('stopwords')
        
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(['subject', 'enron', 'ect'])

    def preprocess_text(self, text):
        if not isinstance(text, str):
            return ""
            
        # Lowercase
        text = text.lower()
        
        # Remove punctuation and digits
        text = text.translate(str.maketrans('', '', string.punctuation + string.digits))
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords
        tokens = [word for word in tokens if word not in self.stop_words]
        
        return " ".join(tokens)

    def train(self):
        print("Loading data...")
        try:
            df = pd.read_csv(self.data_path)
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return

        # Check for columns and try to adapt
        print(f"Columns found: {df.columns.tolist()}")
        
        text_col = 'text'
        label_col = 'spam'
        
        # Case-insensitive search for 'text' or 'email' or 'content'
        if text_col not in df.columns:
            possible_text = [c for c in df.columns if c.lower() in ['text', 'email', 'content', 'message']]
            if possible_text:
                text_col = possible_text[0]
                print(f"Using '{text_col}' as text column.")
            else:
                print("Error: Could not find a text column (expected 'text', 'email', 'content', or 'message').")
                return

        # Case-insensitive search for 'spam', 'label', 'class'
        if label_col not in df.columns:
            possible_label = [c for c in df.columns if c.lower() in ['spam', 'label', 'class', 'target']]
            if possible_label:
                label_col = possible_label[0]
                print(f"Using '{label_col}' as label column.")
            else:
                print("Error: Could not find a label column (expected 'spam', 'label', 'class', or 'target').")
                return

        print("Preprocessing data...")
        # Handle missing values
        df = df.dropna(subset=[text_col, label_col])
        
        df['processed_text'] = df[text_col].apply(self.preprocess_text)
        
        X = self.vectorizer.fit_transform(df['processed_text'])
        y = df[label_col]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        print(f"Model Accuracy: {accuracy_score(y_test, y_pred)}")
        print(classification_report(y_test, y_pred))

    def predict(self, text):
        if not hasattr(self.model, 'classes_'):
             return "Model not trained"

        processed_text = self.preprocess_text(text)
        vectorized_text = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(vectorized_text)[0]
        
        return "Spam" if prediction == 1 else "Not Spam"
