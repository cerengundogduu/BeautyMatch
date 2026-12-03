from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    recommend_products
)

ratings = load_ratings_from_db()

matrix, user_ids, product_ids = (
    create_user_product_matrix(ratings)
)

model = train_model(matrix)

rating_counts = matrix.getnnz(axis=1)

test_users = [
    rating_counts.argmax(),
    next(i for i, count in enumerate(rating_counts)
         if count == 3),
    rating_counts.argmin()
]

for user_index in test_users:

    recommendations = recommend_products(
        model, matrix, user_index, product_ids
    )

    rated_products = {
        product_ids[i]
        for i in matrix[user_index].indices
    }

    recommended_ids = [
        item["product_id"]
        for item in recommendations
    ]

    assert not rated_products.intersection(recommended_ids)
    assert len(recommended_ids) == len(set(recommended_ids))
    assert len(recommendations) <= 10

    assert all(
        1 - 0.000001 <= item["predicted_rating"] <= 5.000001
        for item in recommendations
    )

    print("\nUser:", user_ids[user_index])
    print("Previous ratings:", rating_counts[user_index])
    print("Recommendations:", len(recommendations))
    print("Test passed!")

print("\nAll tests passed!")
