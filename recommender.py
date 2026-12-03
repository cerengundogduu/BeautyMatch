import pandas as pd
from sqlalchemy import text
from database import engine
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


# Load ratings directly from PostgreSQL
def load_ratings_from_db():

    query = text("""
        SELECT user_id, product_id, rating
        FROM ratings
    """)

    with engine.connect() as connection:
        ratings = pd.read_sql(query, connection)

    return ratings


# Create sparse user-product matrix
def create_user_product_matrix(ratings):

    user_indices, user_ids = pd.factorize(
        ratings["user_id"], sort=True
    )

    product_indices, product_ids = pd.factorize(
        ratings["product_id"], sort=True
    )

    matrix = csr_matrix(
        (
            ratings["rating"].to_numpy(),
            (user_indices, product_indices)
        ),
        shape=(len(user_ids), len(product_ids)),
        dtype="float32"
    )

    return matrix, user_ids, product_ids


# Train kNN model
def train_model(matrix):

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(matrix)

    return model


# Find similar users
def find_similar_users(model, matrix, user_index, k=100):

    distances, indices = model.kneighbors(
        matrix[user_index],
        n_neighbors=min(k + 1, matrix.shape[0])
    )

    neighbors = []

    for distance, index in zip(distances[0], indices[0]):

        similarity = 1 - distance

        if index != user_index and similarity > 0.000001:
            neighbors.append((index, similarity))

    return neighbors[:k]


# Generate personalized product recommendations
def recommend_products(
    model, matrix, user_index,
    product_ids, k=100, top_n=10
):

    neighbors = find_similar_users(
        model, matrix, user_index, k
    )

    rated_products = set(matrix[user_index].indices)

    scores = {}
    weights = {}
    support = {}

    for neighbor_index, similarity in neighbors:

        neighbor_ratings = matrix[neighbor_index]

        for product_index, rating in zip(
            neighbor_ratings.indices,
            neighbor_ratings.data
        ):

            if product_index in rated_products:
                continue

            scores[product_index] = (
                scores.get(product_index, 0)
                + float(rating) * similarity
            )

            weights[product_index] = (
                weights.get(product_index, 0)
                + similarity
            )

            support[product_index] = (
                support.get(product_index, 0) + 1
            )

    recommendations = []

    for product_index in scores:

        predicted_rating = (
            scores[product_index] / weights[product_index]
        )

        # Adjust predictions based on neighbor support
        confidence = support[product_index]

        predicted_rating = (
            confidence * predicted_rating + 2 * 3.0
        ) / (confidence + 2)

        recommendations.append({
            "product_id": product_ids[product_index],
            "predicted_rating": float(predicted_rating),
            "support": support[product_index]
        })

    recommendations.sort(
        key=lambda x: (
            x["predicted_rating"],
            x["support"]
        ),
        reverse=True
    )

    return recommendations[:top_n]


# Load product information from PostgreSQL
def load_products_from_db():

    query = text("""
        SELECT product_id, product_name, brand, category
        FROM products
    """)

    with engine.connect() as connection:
        products = pd.read_sql(query, connection)

    return products


# Build popular product list
def build_popularity(ratings):

    popularity = ratings.groupby("product_id").agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    popularity = popularity.sort_values(
        ["rating_count", "average_rating", "product_id"],
        ascending=[False, False, True]
    )

    return popularity.to_dict("records")


# Generate recommendations with fallback
def recommend_with_fallback(
    model, matrix, user_index,
    product_ids, popularity,
    k=100, top_n=10
):

    recommendations = []
    rated_products = set()

    if user_index is not None:

        rated_products = {
            product_ids[index]
            for index in matrix[user_index].indices
        }

        recommendations = recommend_products(
            model, matrix, user_index,
            product_ids, k=k, top_n=top_n
        )

        for item in recommendations:
            item["method"] = "Personalized"

    recommended_ids = {
        item["product_id"]
        for item in recommendations
    }

    # Fill missing recommendations with popular products
    for product in popularity:

        if len(recommendations) >= top_n:
            break

        product_id = product["product_id"]

        if product_id in rated_products:
            continue

        if product_id in recommended_ids:
            continue

        recommendations.append({
            "product_id": product_id,
            "predicted_rating": float(
                product["average_rating"]
            ),
            "support": 0,
            "method": "Popular"
        })

        recommended_ids.add(product_id)

    return recommendations


# Run recommendation system
if __name__ == "__main__":

    ratings = load_ratings_from_db()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(ratings)
    )

    model = train_model(matrix)

    popularity = build_popularity(ratings)

    user_index = matrix.getnnz(axis=1).argmax()

    recommendations = recommend_with_fallback(
        model, matrix, user_index,
        product_ids, popularity
    )

    print("Selected user:", user_ids[user_index])

    if recommendations:

        results = pd.DataFrame(recommendations)

        products = load_products_from_db()

        results = results.merge(
            products, on="product_id", how="left"
        )

        results["predicted_rating"] = (
            results["predicted_rating"].round(2)
        )

        print("\nRecommended makeup products:\n")

        print(results[
            [
                "product_name",
                "predicted_rating",
                "support",
                "method"
            ]
        ].to_string(index=False))

    else:
        print("No recommendations found.")
