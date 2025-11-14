import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

class RestaurantRecommender:
    def __init__(self, data_path: str | Path, top_k: int = 3):
        self.data_path = Path(data_path)
        self.top_k = top_k
        self.df = None
        self.vectorizer = None
        self.restaurant_matrix = None

    def load_data(self) -> None:
        """Carrega o CSV de restaurantes."""
        self.df = pd.read_csv(self.data_path)

        # Cria um texto descritivo único para cada restaurante
        self.df["full_text"] = (
            self.df["name"].astype(str) + " " +
            self.df["category"].astype(str) + " " +
            self.df["price_range"].astype(str) + " " +
            self.df["city"].astype(str) + " " +
            self.df["neighborhood"].astype(str) + " " +
            self.df["description"].astype(str)
        )

    def prepare_embeddings(self) -> None:
        """Gera embeddings TF-IDF para os restaurantes."""
        self.vectorizer = TfidfVectorizer()
        self.restaurant_matrix = self.vectorizer.fit_transform(
            self.df["full_text"]
        )

    def search(self, query: str):
        """Retorna os restaurantes mais semelhantes à consulta."""
        if self.df is None:
            self.load_data()

        if self.restaurant_matrix is None:
            self.prepare_embeddings()

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.restaurant_matrix).flatten()

        self.df["similarity"] = similarities

        results = (
            self.df.sort_values(by="similarity", ascending=False)
            .head(self.top_k)
            .copy()
        )

        return results
