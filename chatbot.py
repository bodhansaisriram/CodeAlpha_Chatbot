import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess(text: str) -> str:
    """
    Cleans and normalizes input text so it can be compared fairly.
    Steps: lowercase -> tokenize -> remove punctuation -> remove stopwords -> lemmatize
    """
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


class FAQChatbot:
    def __init__(self, csv_path: str):
        # Load FAQ dataset
        self.df = pd.read_csv(csv_path)

        # Preprocess every stored question once, in advance
        self.df["processed_question"] = self.df["question"].apply(preprocess)

        # Convert all processed questions into TF-IDF vectors
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["processed_question"])

    def get_response(self, user_input: str, threshold: float = 0.3):
        """
        Takes the user's question, finds the most similar FAQ question,
        and returns its answer along with a confidence score (0 to 1).
        """
        processed_input = preprocess(user_input)
        user_vector = self.vectorizer.transform([processed_input])

        # Cosine similarity between user question and every FAQ question
        similarities = cosine_similarity(user_vector, self.tfidf_matrix)
        best_idx = similarities.argmax()
        best_score = similarities[0][best_idx]

        if best_score < threshold:
            return (
                "Sorry, I couldn't find a relevant answer. "
                "Could you rephrase your question?",
                best_score,
            )

        return self.df.iloc[best_idx]["answer"], best_score


if __name__ == "__main__":
    bot = FAQChatbot("faqs.csv")
    print("FAQ Chatbot is ready! Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == "exit":
            print("Bot: Goodbye!")
            break

        answer, score = bot.get_response(user_input)
        print(f"Bot: {answer}   (confidence: {score:.2f})\n")
