import re
import spacy

nlp = spacy.load("en_core_web_sm")


def preprocess_text(text: str):

    # 1. Lowercase
    text = text.lower()

    # 2. Remove special characters/punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # 3. Remove numbers
    text = re.sub(r"\d+", "", text)

    # 4. Remove extra whitespace
    text = " ".join(text.split())

    # 5. spaCy processing
    doc = nlp(text)

    cleaned_tokens = []

    for token in doc:

        # Remove stopwords
        if token.is_stop:
            continue

        # Lemmatization
        lemma = token.lemma_

        # Remove empty tokens
        if lemma.strip():
            cleaned_tokens.append(lemma)

    return " ".join(cleaned_tokens)