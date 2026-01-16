import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
import string
import os
import spacy
from wordcloud import WordCloud
from collections import Counter
import matplotlib.pyplot as plt
from nltk.probability import FreqDist
import seaborn as sns
import ssl
import re

class SpamClassifier:
    def __init__(self, data_path='data/emails.csv'):
        self.data_path = data_path
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = MultinomialNB()
        self.stop_words = set()
        self.test_results = None
        self.df = None
        self.dataset_stats = {} # Store dynamic stats
        self.routing_rules = {
            "Finance": ['invoice', 'payment', 'bank', 'dollar', 'account', 'budget', 'tax'],
            "HR": ['resume', 'interview', 'hiring', 'candidate', 'salary', 'benefits'],
            "Legal": ['contract', 'legal', 'law', 'sue', 'agreement', 'compliance', 'gdpr', 'privacy', 'regulation'],
            "IT": ['password', 'login', 'server', 'software', 'phishing', 'security', 'vpn']
        }
        self._prepare_nltk()
        
        # Initialize Sentiment Analyzer
        self.sia = SentimentIntensityAnalyzer()
        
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
        # Bypass SSL verification for NLTK downloads
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context

        # Check and download punkt
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            print("Downloading punkt...")
            nltk.download('punkt')
            
        # Check and download punkt_tab (needed for newer nltk versions)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            try:
                print("Downloading punkt_tab...")
                nltk.download('punkt_tab')
            except Exception:
                pass # Might fail on older NLTK versions, which is fine

        # Check and download stopwords
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            print("Downloading stopwords...")
            nltk.download('stopwords')

        # Check and download vader_lexicon
        try:
            nltk.data.find('sentiment/vader_lexicon.zip')
        except LookupError:
            print("Downloading vader_lexicon...")
            nltk.download('vader_lexicon')
        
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

    def get_sentiment(self, text):
        """
        Analyzes the sentiment of the text using NLTK VADER.
        Returns a dictionary with scores and a label.
        """
        scores = self.sia.polarity_scores(str(text))
        compound = scores['compound']
        
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
            
        return {
            "label": label,
            "score": compound,
            "details": scores
        }

    def load_data(self, new_path):
        """
        Loads a new dataset and retrains the model.
        """
        if not os.path.exists(new_path):
            return f"Error: File not found at {new_path}"
        
        self.data_path = new_path
        self.train()
        return f"Successfully loaded and trained on {os.path.basename(new_path)}"

    def train(self):
        print(f"Loading data from {self.data_path}...")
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

        # Calculate and store stats
        total_count = len(df)
        train_count = len(df_train)
        test_count = len(df_test)
        # Assuming 0 is Ham
        ham_count = len(df[df[label_col] == 0])
        
        self.dataset_stats = {
            "total": total_count,
            "train": train_count,
            "test": test_count,
            "ham": ham_count,
            "filename": os.path.basename(self.data_path)
        }

        print(f"Model Accuracy: {accuracy_score(y_test, y_pred)}")
        print(classification_report(y_test, y_pred))

    def get_dataset_summary(self):
        """
        Returns a dictionary of dataset statistics for the UI.
        """
        if not self.dataset_stats:
            return {
                "total": 0, "train": 0, "test": 0, "ham": 0, "filename": "None"
            }
        return self.dataset_stats

    def predict(self, text):
        if not hasattr(self.model, 'classes_'):
             return "Model not trained", {}, {}

        processed_text = self.preprocess_text(text)
        vectorized_text = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(vectorized_text)[0]
        
        # Extract entities for display
        entities = self.extract_entities(text)
        
        # Analyze sentiment
        sentiment = self.get_sentiment(text)

        return ("Spam" if prediction == 1 else "Not Spam"), entities, sentiment

    def get_diagnostics(self):
        if self.test_results is None:
            return "Model not trained or no test data available.", None, pd.DataFrame(), pd.DataFrame(), ""
            
        y_true = self.test_results['actual']
        y_pred = self.test_results['predicted']
        
        # Calculate confusion matrix (Assuming 0=Ham, 1=Spam)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        
        stats = (
            f"Total Test Samples: {len(self.test_results)}\n"
            f"Accuracy: {accuracy_score(y_true, y_pred):.4f} (Correct Predictions / Total Samples)\n"
            f"Precision: {precision_score(y_true, y_pred):.4f} (True Positives / (True Positives + False Positives))\n"
            f"Recall: {recall_score(y_true, y_pred):.4f} (True Positives / (True Positives + False Negatives))\n"
            f"F1-Score: {f1_score(y_true, y_pred):.4f} (Harmonic Mean of Precision and Recall)\n\n"
            f"Confusion Matrix:\n"
            f"- True Negatives (Ham correctly identified): {tn}\n"
            f"- False Positives (Ham wrongly marked as Spam): {fp}\n"
            f"- False Negatives (Spam wrongly marked as Ham): {fn}\n"
            f"- True Positives (Spam correctly identified): {tp}"
        )
        
        # Create Seaborn Heatmap
        fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], ax=ax_cm)
        ax_cm.set_xlabel('Predicted Label')
        ax_cm.set_ylabel('True Label')
        ax_cm.set_title('Confusion Matrix')
        plt.tight_layout()
        
        # Filter misclassified examples
        fp_df = self.test_results[(self.test_results['actual'] == 0) & (self.test_results['predicted'] == 1)]
        fn_df = self.test_results[(self.test_results['actual'] == 1) & (self.test_results['predicted'] == 0)]
        
        # Interpretation Guide
        interpretation = (
            "### Interpretation Guide\n"
            "*   **Accuracy (>95%)**: Excellent. The model is correct most of the time.\n"
            "*   **Precision (>95%)**: Very High. Users can trust that items in the Spam folder are actually spam (Low False Positives).\n"
            "*   **Recall (~92%)**: Good. Most spam is caught, but ~8% might slip into the Inbox (False Negatives).\n"
            "*   **F1-Score (>95%)**: Strong. The model has a good balance between catching spam and avoiding false alarms."
        )
        
        return stats, fig_cm, fp_df[['text']], fn_df[['text']], interpretation

    def route_email(self, text):
        """
        Public method to route an email based on keywords.
        Returns department name and the list of keywords found.
        """
        text = str(text).lower()
        best_dept = "General Operations"
        best_matches = []
        
        # Check all departments
        for dept, keywords in self.routing_rules.items():
            # Use regex to match whole words only
            matches = [k for k in keywords if re.search(r'\b' + re.escape(k) + r'\b', text)]
            
            # Select department with the most matching keywords
            if len(matches) > len(best_matches):
                best_matches = matches
                best_dept = dept

        return best_dept, best_matches

    def get_routing_rules_df(self):
        data = []
        for dept, keywords in self.routing_rules.items():
            data.append({"Department": dept, "Keywords": ", ".join(keywords)})
        data.append({"Department": "General Operations", "Keywords": "No matches found"})
        return pd.DataFrame(data)

    def _calculate_quality(self, text):
        if not isinstance(text, str) or not text:
            return 0.0, 0
        tokens = text.lower().split()
        if not tokens:
            return 0.0, 0
        ttr = len(set(tokens)) / len(tokens)
        return round(ttr, 2), len(tokens)

    def get_dataset_stats(self):
        """
        Generates insights for the Dataset Insights tab:
        1. Top 50 most frequent tokens (Plot).
        2. WordCloud image.
        3. Entity distribution (Sampled) - Plot.
        """
        if self.df is None:
            return None, None, None

        # 1. Word Frequency (Top 50) - Plot
        all_text = " ".join(self.df['processed_text'].astype(str))
        tokens = all_text.split()
        
        fdist = FreqDist(tokens)
        top_50 = fdist.most_common(50)
        
        words = [w[0] for w in top_50]
        counts = [w[1] for w in top_50]
        
        fig_freq, ax_freq = plt.subplots(figsize=(8, 6))
        ax_freq.bar(words, counts, color='#10B981')
        ax_freq.set_title("Top 50 Most Frequent Tokens")
        ax_freq.set_ylabel("Frequency")
        plt.xticks(rotation=90)
        plt.tight_layout()

        # 2. WordCloud
        wc = WordCloud(width=800, height=400, background_color='white').generate(all_text)
        wc_image = wc.to_image()

        # 3. Entity Stats (Sampled for speed) - Plot
        # Filter for HAM (assuming 0 is Ham)
        ham_df = self.df[self.df['spam'] == 0].copy()
        
        # Take a sample of 50 emails to avoid freezing the UI
        sample_texts = ham_df['text'].sample(min(50, len(ham_df))).tolist()
        entity_counts = Counter()
        
        for text in sample_texts:
            doc = self.nlp(str(text))
            for ent in doc.ents:
                entity_counts[ent.label_] += 1
        
        # Create Entity Plot
        ent_labels = list(entity_counts.keys())
        ent_values = list(entity_counts.values())
        
        fig_ent, ax_ent = plt.subplots(figsize=(8, 4))
        ax_ent.bar(ent_labels, ent_values, color='#F59E0B')
        ax_ent.set_title("Named Entity Distribution (Sampled)")
        ax_ent.set_ylabel("Count")
        plt.xticks(rotation=45)
        plt.tight_layout()

        return fig_freq, wc_image, fig_ent

    def get_routing_stats(self):
        """
        Generates insights for the Department Routing tab:
        1. Ham email routing (Categorization).
        2. Routing Rules DataFrame.
        3. Department Quality Diagram (Matplotlib Figure).
        4. Routing Distribution (Matplotlib Figure).
        5. Sentiment by Department (Matplotlib Figure).
        6. Separate DataFrames for each department.
        """
        if self.df is None:
            return pd.DataFrame(), pd.DataFrame(), None, None, None, {}

        # Filter for HAM (assuming 0 is Ham)
        ham_df = self.df[self.df['spam'] == 0].copy()

        # Use the public method now
        # Note: route_email now returns a tuple, so we take the first element (Department)
        ham_df['Suggested Department'] = ham_df['text'].apply(lambda x: self.route_email(x)[0])
        
        # Calculate Quality Metrics for Ham emails
        metrics = ham_df['text'].apply(self._calculate_quality)
        ham_df['Lexical Diversity'] = metrics.apply(lambda x: x[0])
        ham_df['Word Count'] = metrics.apply(lambda x: x[1])
        
        # Calculate Sentiment for Ham emails
        ham_df['Sentiment Score'] = ham_df['text'].apply(lambda x: self.get_sentiment(x)['score'])
        ham_df['Sentiment Label'] = ham_df['text'].apply(lambda x: self.get_sentiment(x)['label'])
        
        # Combine Label and Score into one column
        ham_df['Sentiment'] = ham_df.apply(lambda row: f"{row['Sentiment Label']} ({row['Sentiment Score']:.2f})", axis=1)
        
        # Truncate text for display (max 2000 chars) - Increased from 300
        ham_df['text_preview'] = ham_df['text'].apply(lambda x: str(x)[:2000] + "..." if len(str(x)) > 2000 else str(x))
        
        # Reorder columns for the view
        routing_view = ham_df[['text_preview', 'Suggested Department', 'Lexical Diversity', 'Word Count', 'Sentiment']].head(20)

        # 3. Department Quality Diagram
        dept_stats = ham_df.groupby('Suggested Department')['Lexical Diversity'].mean()
        fig_dept, ax_dept = plt.subplots(figsize=(8, 4))
        dept_stats.plot(kind='bar', ax=ax_dept, color='#4F46E5')
        ax_dept.set_title("Average Language Complexity (Lexical Diversity) by Department")
        ax_dept.set_ylabel("Diversity Score (0-1)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 4. Routing Distribution Diagram
        routing_counts = ham_df['Suggested Department'].value_counts()
        fig_routing, ax_routing = plt.subplots(figsize=(8, 4))
        routing_counts.plot(kind='bar', ax=ax_routing, color='#3B82F6')
        ax_routing.set_title("Number of Emails Routed per Department")
        ax_routing.set_ylabel("Number of Emails")
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 5. Sentiment by Department Diagram (New)
        dept_sentiment = ham_df.groupby('Suggested Department')['Sentiment Score'].mean()
        fig_sent, ax_sent = plt.subplots(figsize=(8, 4))
        dept_sentiment.plot(kind='bar', ax=ax_sent, color='#EC4899')
        ax_sent.set_title("Average Sentiment Score by Department (-1 to +1)")
        ax_sent.set_ylabel("Sentiment Score")
        plt.axhline(0, color='black', linewidth=0.8) # Add zero line
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 6. Separate DataFrames for each department
        dept_dfs = {}
        # Get all unique departments including "General Operations"
        all_depts = list(self.routing_rules.keys()) + ["General Operations"]
        
        for dept in all_depts:
            # Filter for this department
            dept_specific_df = ham_df[ham_df['Suggested Department'] == dept].copy()
            # Select relevant columns (Using text_preview instead of text)
            dept_dfs[dept] = dept_specific_df[['text_preview', 'Lexical Diversity', 'Word Count', 'Sentiment']]

        return routing_view, self.get_routing_rules_df(), fig_dept, fig_routing, fig_sent, dept_dfs
