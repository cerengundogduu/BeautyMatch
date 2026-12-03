from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    build_popularity,
    recommend_with_fallback
)

ratings = load_ratings_from_db()

matrix, user_ids, product_ids = (
    create_user_product_matrix(ratings)
)

model = train_model(matrix)

popularity = build_popularity(ratings)

rating_counts = matrix.getnnz(axis=1)

test_users = [
    ("Active user", rating_counts.argmax()),
    ("Low activity user", rating_counts.argmin()),
    ("New user", None)
]

for user_type, user_index in test_users:

    recommendations = recommend_with_fallback(
        model, matrix, user_index,
        product_ids, popularity
    )

    personalized = sum(
        item["method"] == "Personalized"
        for item in recommendations
    )

    popular = sum(
        item["method"] == "Popular"
        for item in recommendations
    )

    recommended_ids = {
        item["product_id"]
        for item in recommendations
    }

    assert len(recommendations) == 10
    assert len(recommended_ids) == 10

    if user_index is not None:
        rated_ids = {
            product_ids[index]
            for index in matrix[user_index].indices
        }

        assert not rated_ids.intersection(
            recommended_ids
        )
    else:
        assert personalized == 0
        assert popular == 10

    print("\nUser type:", user_type)
    print("Total recommendations:", len(recommendations))
    print("Personalized:", personalized)
    print("Popular:", popular)
    print("Test passed!")

print("\nAll fallback tests passed!")
