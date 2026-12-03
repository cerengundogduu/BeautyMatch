from sqlalchemy import text
from database import engine
from prepare_data import load_products, load_ratings


def import_data():
    products = load_products()
    ratings = load_ratings(products)

    products = products[
        products["product_id"].isin(ratings["product_id"])
    ]

    users = ratings[["user_id"]].drop_duplicates()

    # Convert missing product values to None
    products = products.astype(object).where(
        products.notna(), None
    )

    with engine.begin() as connection:

        # Insert users
        connection.execute(
            text("""
                INSERT INTO users (user_id)
                VALUES (:user_id)
                ON CONFLICT (user_id) DO NOTHING
            """),
            users.to_dict("records")
        )

        # Insert products
        connection.execute(
            text("""
                INSERT INTO products
                (product_id, product_name, brand, category)
                VALUES
                (:product_id, :product_name, :brand, :category)
                ON CONFLICT (product_id) DO NOTHING
            """),
            products.to_dict("records")
        )

        # Insert ratings
        connection.execute(
            text("""
                INSERT INTO ratings
                (user_id, product_id, rating, reviewed_at)
                VALUES
                (:user_id, :product_id, :rating, :reviewed_at)
                ON CONFLICT (user_id, product_id) DO NOTHING
            """),
            ratings.to_dict("records")
        )

    print("Data import completed successfully!")
    print("Users:", len(users))
    print("Products:", len(products))
    print("Ratings:", len(ratings))


if __name__ == "__main__":
    import_data()
