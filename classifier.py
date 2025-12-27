import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import string
import os
import spacy
from wordcloud import WordCloud
from collections import Counter

class SpamClassifier:
    def __init__(self, data_path='data/emails.csv'):
        self.data_path = data_path
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = MultinomialNB()
        self.stop_words = set()
        self.test_results = None
        self.df = None
        self.routing_rules = {
            "Finance": ['invoice', 'payment', 'bank', 'dollar', 'money', 'account'],
            "HR": ['resume', 'interview', 'hiring', 'job', 'candidate', 'salary'],
            "Legal": ['contract', 'legal', 'law', 'sue', 'agreement', 'compliance'],
            "IT": ['password', 'login', 'server', 'system', 'access', 'software']
        }
        self._prepare_nltk()
        
        # Load Spacy model for NER
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading Spacy model...")
            from spacy.cli import download
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")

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

    def extract_entities(self, text):
        """
        Extracts named entities from the text using Spacy NER.
        Returns a dictionary of entity types and their values.
        """
        doc = self.nlp(text)
        entities = {}
        for ent in doc.ents:
            if ent.label_ not in entities:
                entities[ent.label_] = []
            if ent.text not in entities[ent.label_]:
                entities[ent.label_].append(ent.text)
        return entities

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
        self.df = df  # Save full dataframe for monitoring/insights
        
        # Split dataframe first to keep raw text for analysis
        df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
        
        self.test_results = df_test.copy()
        
        X_train = self.vectorizer.fit_transform(df_train['processed_text'])
        X_test = self.vectorizer.transform(df_test['processed_text'])
        
        y_train = df_train[label_col]
        y_test = df_test[label_col]
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        self.test_results['actual'] = y_test
        self.test_results['predicted'] = y_pred
        # Ensure we have a 'text' column for display
        if text_col != 'text':
             self.test_results['text'] = self.test_results[text_col]

        print(f"Model Accuracy: {accuracy_score(y_test, y_pred)}")
        print(classification_report(y_test, y_pred))

    def predict(self, text):
        if not hasattr(self.model, 'classes_'):
             return "Model not trained", {}

        processed_text = self.preprocess_text(text)
        vectorized_text = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(vectorized_text)[0]
        
        # Extract entities for display
        entities = self.extract_entities(text)

        return ("Spam" if prediction == 1 else "Not Spam"), entities

    def get_diagnostics(self):
        if self.test_results is None:
            return "Model not trained or no test data available.", pd.DataFrame(), pd.DataFrame()
            
        y_true = self.test_results['actual']
        y_pred = self.test_results['predicted']
        
        # Calculate confusion matrix (Assuming 0=Ham, 1=Spam)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        
        stats = (
            f"Total Test Samples: {len(self.test_results)}\n"
            f"Accuracy: {accuracy_score(y_true, y_pred):.2%}\n\n"
            f"Confusion Matrix:\n"
            f"- True Negatives (Ham correctly identified): {tn}\n"
            f"- False Positives (Ham wrongly marked as Spam): {fp}\n"
            f"- False Negatives (Spam wrongly marked as Ham): {fn}\n"
            f"- True Positives (Spam correctly identified): {tp}"
        )
        
        # Filter misclassified examples
        fp_df = self.test_results[(self.test_results['actual'] == 0) & (self.test_results['predicted'] == 1)]
        fn_df = self.test_results[(self.test_results['actual'] == 1) & (self.test_results['predicted'] == 0)]
        
        return stats, fp_df[['text']], fn_df[['text']]

    def _route_email(self, text):
        text = str(text).lower()
        for dept, keywords in self.routing_rules.items():
            if any(k in text for k in keywords):
                return dept
        return "General Operations"

    def get_routing_rules_df(self):
        data = []
        for dept, keywords in self.routing_rules.items():
            data.append({"Department": dept, "Keywords": ", ".join(keywords)})
        data.append({"Department": "General Operations", "Keywords": "No matches found"})
        return pd.DataFrame(data)

    def get_global_stats(self):
        """
        Generates insights for the Monitoring tab:
        1. Top 50 most frequent tokens.
        2. WordCloud image.
        3. Ham email routing (Categorization).
        4. Entity distribution (Sampled).
        5. Routing Rules DataFrame.
        """
        if self.df is None:
            return None, None, pd.DataFrame(), None, pd.DataFrame()

        # 1. Word Frequency (Top 50)
        all_text = " ".join(self.df['processed_text'].astype(str))
        tokens = all_text.split()
        freq_dist = Counter(tokens)
        top_50 = dict(freq_dist.most_common(50))

        # 2. WordCloud
        wc = WordCloud(width=800, height=400, background_color='white').generate(all_text)
        wc_image = wc.to_image()

        # 3. Ham Routing (Categorization)
        # Filter for HAM (assuming 0 is Ham)
        ham_df = self.df[self.df['spam'] == 0].copy()

        ham_df['Suggested Department'] = ham_df['text'].apply(self._route_email)
        routing_view = ham_df[['text', 'Suggested Department']].head(20)

        # 4. Entity Stats (Sampled for speed)
        # Take a sample of 50 emails to avoid freezing the UI
        sample_texts = ham_df['text'].sample(min(50, len(ham_df))).tolist()
        entity_counts = Counter()
        
        for text in sample_texts:
            doc = self.nlp(str(text))
            for ent in doc.ents:
                entity_counts[ent.label_] += 1

        return top_50, wc_image, routing_view, dict(entity_counts), self.get_routing_rules_df()
