import pandas as pd
from sqlalchemy import text
from database import engine

from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    build_popularity,
    recommend_with_fallback
)


# Save recommendations to PostgreSQL
def save_recommendations(user_id, recommendations):

    records = []

    for rank, item in enumerate(recommendations, start=1):

        records.append({
            "user_id": str(user_id),
            "product_id": str(item["product_id"]),
            "predicted_rating": round(
                float(item["predicted_rating"]), 2
            ),
            "recommendation_rank": rank,
            "support": int(item["support"]),
            "method": item["method"]
        })

    with engine.begin() as connection:

        # Remove previous recommendations for this user
        connection.execute(
            text("""
                DELETE FROM recommendations
                WHERE user_id = :user_id
            """),
            {"user_id": str(user_id)}
        )

        # Insert new recommendations
        if records:

            connection.execute(
                text("""
                    INSERT INTO recommendations (
                        user_id,
                        product_id,
                        predicted_rating,
                        recommendation_rank,
                        support,
                        method
                    )
                    VALUES (
                        :user_id,
                        :product_id,
                        :predicted_rating,
                        :recommendation_rank,
                        :support,
                        :method
                    )
                """),
                records
            )

    return len(records)


# Read saved recommendations from PostgreSQL
def load_saved_recommendations(user_id):

    query = text("""
        SELECT
            r.recommendation_rank,
            p.product_name,
            r.predicted_rating,
            r.support,
            r.method
        FROM recommendations r
        INNER JOIN products p
            ON r.product_id = p.product_id
        WHERE r.user_id = :user_id
        ORDER BY r.recommendation_rank
    """)

    with engine.connect() as connection:

        results = pd.read_sql(
            query,
            connection,
            params={"user_id": str(user_id)}
        )

    return results


# Generate and save recommendations
if __name__ == "__main__":

    ratings = load_ratings_from_db()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(ratings)
    )

    model = train_model(matrix)

    popularity = build_popularity(ratings)

    user_index = matrix.getnnz(axis=1).argmax()

    user_id = user_ids[user_index]

    recommendations = recommend_with_fallback(
        model,
        matrix,
        user_index,
        product_ids,
        popularity,
        k=100,
        top_n=10
    )

    saved_count = save_recommendations(
        user_id, recommendations
    )

    print("Selected user:", user_id)
    print("Saved recommendations:", saved_count)

    results = load_saved_recommendations(user_id)

    print("\nRECOMMENDATIONS FROM DATABASE\n")
    print(results.to_string(index=False))

    print("\nDatabase integration successful!")
