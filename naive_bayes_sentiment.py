import re
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+|#\w+', ' ', text)
    text = re.sub(r"[^a-z0-9\s']", ' ', text)
    text = re.sub(r"\s+", ' ', text).strip()
    return text


def main():
    csv_path = 'Prabowo Subianto.csv'
    df = pd.read_csv(csv_path)

    if 'Text' not in df.columns or 'label' not in df.columns:
        raise ValueError('Dataset harus memiliki kolom Text dan label')

    df = df.dropna(subset=['Text', 'label']).copy()
    df['clean_text'] = df['Text'].astype(str).map(clean_text)

    X = df['clean_text'].tolist()
    y = df['label'].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = CountVectorizer(stop_words='english', min_df=2)
    X_train_counts = vectorizer.fit_transform(X_train)
    X_test_counts = vectorizer.transform(X_test)

    tfidf_transformer = TfidfTransformer()
    X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
    X_test_tfidf = tfidf_transformer.transform(X_test_counts)

    model = MultinomialNB(alpha=1.0)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    print('=== Dataset Summary ===')
    print(f'Total tweets: {len(df)}')
    print(df['label'].value_counts().to_string())
    print('\n=== Preprocessing ===')
    print('Text cleaned and vectorized with CountVectorizer + TF-IDF.')
    print('\n=== Model Evaluation ===')
    print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
    print('\nClassification report:')
    print(classification_report(y_test, y_pred, digits=4))
    print('Confusion matrix:')
    print(confusion_matrix(y_test, y_pred))

    print('\n=== Example predictions ===')
    num_examples = min(3, len(X_test))
    for i in range(num_examples):
        text = X_test[i]
        ex_counts = vectorizer.transform([text])
        ex_tfidf = tfidf_transformer.transform(ex_counts)
        pred = model.predict(ex_tfidf)[0]
        actual = y_test[i]
        match = '✓' if pred == actual else '✗'
        print(f'{match} "{df[df["clean_text"] == text]["Text"].values[0][:100]}"')
        print(f'  Predicted: {pred}, Actual: {actual}\n')


if __name__ == '__main__':
    main()
