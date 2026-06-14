# %% [markdown]
# # Week 5 Assignment: Building a Sentiment Analysis Model
# 
# **Objective:** <br>
# This assignment will help you reinforce your understanding of the close relationship between machine learning and natural language processing by implementing and training a sentiment analysis model.
# 
# **Task:** <br>
# * Preprocessing the text data from IMDB movie reviews to ensure the model trains effectively. <br>
# * Implementing and training a sentiment analysis model using the SVM classifier.
# 
# ---

# %% [markdown]
# # Preparation and Environment Setup
# 
# **# Import Libraries**

# %%
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt

from bs4 import BeautifulSoup # For parsing HTML content
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download("punkt_tab") # For tokenization support
nltk.download('omw-1.4') # For lemmatization support

# %% [markdown]
# ***
# **# Load Dataset**

# %%
df = pd.read_csv('IMDB Dataset.csv')

print(df.head())
print(df.info())
print(df.shape)
print(df['review'].isnull().sum())

# %%
df["sentiment"].value_counts()

# %% [markdown]
# Dataset Overview:
# * 2 Columns, 50000 rows
# * 25000 positive, 25000 negative
# * 0 null values
# * str datatype

# %% [markdown]
# ***
# **# Create Sentiment Labels**

# %%
df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
print(df.head())

# %% [markdown]
# ***
# # Text Preprocessing Techniques
# 
# *such as tokenization, stop-word removal, stemming and lemmatization, and vectorization*

# %%
# Data Preprocessing

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    
    # Remove non-alphabetic characters and convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    
    # Tokenize the text
    tokens = nltk.word_tokenize(text)
    
    # Remove stop words and lemmatize
    cleaned_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words
    ]
    
    return ' '.join(cleaned_tokens)

# %%
# Apply Preprocessing

df['cleaned_review'] = df['review'].apply(preprocess_text)
print(df[['review', 'cleaned_review', 'sentiment']].head())

# Error - nltk.download("punkt_tab") was missing, added to the top of the code.


# %% [markdown]
# ***
# # Model Implementation and Training
# 
# * Utilize the SVM classifier to develop your sentiment analysis model. 
# * Split the dataset into training and testing sets to validate the model’s performance.
# * Train the model on the preprocessed data.

# %%
# Train-Test Split

X = df['cleaned_review']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# %%
# Train the SVM on the vectorized training data (e.g., TF-IDF vectors). 

tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# %%
# Train SVM with Linear Kernel, and adjust the regularization parameter C to find the best performance.

svm_model = LinearSVC(C=1.0, random_state=42)
svm_model.fit(X_train_tfidf, y_train)

# %%
# Confusion Matrix and Classification Report for Test Set

y_pred = svm_model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# %%
# Confusion Matrix to evaluate the performance of the model on the test set.

cm = confusion_matrix(y_test, y_pred)
cm # Confusion matrix values: [[TN, FP], [FN, TP]]

# %%
# Monitor for overfitting, and implement cross-validation to evaluate the model's performance on unseen data.

cv_scores = cross_val_score(svm_model, X_train_tfidf, y_train, cv=5) # 5-fold cross-validation, adjust cv as needed, and use the same vectorizer for the cross-validation data.
print(f"Cross-validation scores: {cv_scores}")
print(f"Average CV score: {np.mean(cv_scores)}")   

# %% [markdown]
# ***
# # Test the Model

# %%
# Test using the trained model on new, unseen reviews to evaluate its generalization performance.

new_reviews = ["This movie is amazing!", 
               "I didn't like this film at all.",
               "The plot was predictable and the acting was subpar.",
               "An absolute masterpiece with stunning visuals and a gripping storyline."
]

new_reviews_cleaned = [preprocess_text(review) for review in new_reviews]
new_reviews_tfidf = tfidf_vectorizer.transform(new_reviews_cleaned)
new_predictions = svm_model.predict(new_reviews_tfidf)

for review, pred in zip(new_reviews, new_predictions):
    sentiment = "Positive" if pred == 1 else "Negative"
    print(f"Review: '{review}' -> Predicted Sentiment: {sentiment}")


