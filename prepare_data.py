import gzip
import csv
import ast
import pandas as pd


def load_products():
    products = []

    with gzip.open("data/meta_Beauty.csv.gz", "rt") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 3:
                continue

            for index, field in enumerate(row[2:], start=2):
                if not field.startswith("["):
                    continue

                try:
                    categories = ast.literal_eval(field)
                except (ValueError, SyntaxError):
                    continue

                if not isinstance(categories, list):
                    continue

                for category in categories:
                    if category[:2] == ["Beauty", "Makeup"]:
                        brand = row[2] if index == 3 else None

                        products.append({
                            "product_id": row[0],
                            "product_name": row[1],
                            "brand": brand or None,
                            "category": " > ".join(category[2:]) or "Makeup"
                        })
                        break
                else:
                    continue

                break

    df = pd.DataFrame(products)
    df = df.drop_duplicates(subset="product_id")

    return df


def load_ratings(products):
    reviews = pd.read_json(
        "data/reviews_Beauty_5.json.gz",
        lines=True,
        dtype={"asin": str, "reviewerID": str}
    )

    # Select required columns
    ratings = reviews[
        ["reviewerID", "asin", "overall", "unixReviewTime"]
    ].copy()

    # Rename columns
    ratings = ratings.rename(columns={
        "reviewerID": "user_id",
        "asin": "product_id",
        "overall": "rating",
        "unixReviewTime": "reviewed_at"
    })

    # Keep only makeup products
    ratings = ratings[
        ratings["product_id"].isin(products["product_id"])
    ].copy()

    # Convert rating and date values
    ratings["rating"] = pd.to_numeric(
        ratings["rating"], errors="coerce"
    )

    ratings["reviewed_at"] = pd.to_datetime(
        ratings["reviewed_at"], unit="s",
        utc=True, errors="coerce"
    )

    # Remove missing and invalid values
    ratings = ratings.dropna()
    ratings = ratings[ratings["rating"].between(1, 5)]

    # Keep the latest rating for each user-product pair
    ratings = ratings.sort_values("reviewed_at")
    ratings = ratings.drop_duplicates(
        subset=["user_id", "product_id"],
        keep="last"
    )

    return ratings.reset_index(drop=True)


if __name__ == "__main__":
    products = load_products()
    ratings = load_ratings(products)

    products = products[
        products["product_id"].isin(ratings["product_id"])
    ]

    print("Total products:", len(products))
    print("Total ratings:", len(ratings))
    print("Total users:", ratings["user_id"].nunique())

    print("\nSample ratings:")
    print(ratings.head())

