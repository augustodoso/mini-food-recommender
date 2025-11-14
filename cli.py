from recommender import RestaurantRecommender

def main():
    print("=== Mini iFood Recommender ===")
    print("Digite algo como: 'quero comida japonesa barata na zona sul'")
    print("Ou 'quero algo saudável para almoço'")
    print()

    recommender = RestaurantRecommender(
        data_path="../data/restaurants.csv",
        top_k=3
    )

    query = input("Sua busca (ou 'sair' p/ encerrar): ").strip().lower()

    if query in ["sair", "exit", "quit"]:
        print("Encerrando...")
        return

    results = recommender.search(query)

    if results.empty:
        print("Nenhum restaurante encontrado para a sua busca.")
        return

    print("\nRecomendações:\n")

    for _, row in results.iterrows():
        print("-" * 50)
        print(f"Nome: {row['name']}")
        print(f"Categoria: {row['category']}")
        print(f"Faixa de preço: {row['price_range']}")
        print(f"Localização: {row['neighborhood']} - {row['city']}")
        print(f"Descrição: {row['description']}")
        print(f"Score de similaridade: {row['similarity']:.3f}")
        print("-" * 50)

if __name__ == "__main__":
    main()
