import json
import pandas as pd
from time import perf_counter

from evaluate import split_data

from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    recommend_products,
    build_popularity,
    recommend_with_fallback
)


def evaluate_final(train, test, method, top_n=10):

    start = perf_counter()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(train)
    )

    model = train_model(matrix)

    popularity = build_popularity(train)

    user_lookup = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    relevant = test[test["rating"] >= 4]

    precisions = []
    recalls = []
    f1_scores = []

    covered_users = 0

    for user_id, group in relevant.groupby("user_id"):

        user_index = user_lookup[user_id]

        actual = set(group["product_id"])

        rated_ids = {
            product_ids[index]
            for index in matrix[user_index].indices
        }

        if method == "Personalized":

            recommendations = recommend_products(
                model, matrix, user_index,
                product_ids, k=100, top_n=top_n
            )

        elif method == "Hybrid":

            recommendations = recommend_with_fallback(
                model, matrix, user_index,
                product_ids, popularity,
                k=100, top_n=top_n
            )

        else:

            recommendations = []

            for product in popularity:

                if product["product_id"] in rated_ids:
                    continue

                recommendations.append(product)

                if len(recommendations) == top_n:
                    break

        predicted = {
            item["product_id"]
            for item in recommendations
        }

        if predicted:
            covered_users += 1

        hits = len(actual.intersection(predicted))

        precision = hits / top_n
        recall = hits / len(actual)

        if precision + recall > 0:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    total_users = len(precisions)

    return {
        "method": method,
        "evaluated_users": total_users,
        "precision": sum(precisions) / total_users,
        "recall": sum(recalls) / total_users,
        "f1_score": sum(f1_scores) / total_users,
        "coverage": covered_users / total_users,
        "execution_time": perf_counter() - start
    }


if __name__ == "__main__":

    ratings = load_ratings_from_db()

    train, test = split_data(ratings)

    methods = [
        "Personalized",
        "Popularity",
        "Hybrid"
    ]

    all_results = []

    for method in methods:

        print("Evaluating:", method)

        results = evaluate_final(
            train, test, method
        )

        all_results.append(results)

    comparison = pd.DataFrame(all_results)

    print("\nFINAL MODEL COMPARISON\n")

    print(comparison.round(4).to_string(index=False))

    with open("model_metrics.json", "w") as file:

        json.dump(all_results, file, indent=4)

    print("\nModel metrics saved successfully!")
    print("Final evaluation completed!")
