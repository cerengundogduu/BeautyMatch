import streamlit as st
from sqlalchemy import text
from database import engine

from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    build_popularity,
    recommend_with_fallback
)

from save_recommendations import (
    save_recommendations,
    load_saved_recommendations
)


# Page configuration
st.set_page_config(
    page_title="BeautyMatch",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load database statistics
def load_database_statistics():

    query = text("""
        SELECT
            (SELECT COUNT(*) FROM users) AS total_users,
            (SELECT COUNT(*) FROM products) AS total_products,
            (SELECT COUNT(*) FROM ratings) AS total_ratings
    """)

    with engine.connect() as connection:

        result = connection.execute(
            query
        ).mappings().one()

    return dict(result)


# Load user profiles
def load_user_profiles():

    query = text("""
        SELECT
            u.user_id,
            COUNT(r.rating_id) AS rating_count
        FROM users u
        LEFT JOIN ratings r
            ON u.user_id = r.user_id
        GROUP BY u.user_id
        ORDER BY rating_count DESC, u.user_id
    """)

    with engine.connect() as connection:

        users = connection.execute(
            query
        ).mappings().all()

    return {
        row["user_id"]: row["rating_count"]
        for row in users
    }


# Generate personalized recommendations
def generate_user_recommendations(user_id):

    ratings = load_ratings_from_db()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(ratings)
    )

    model = train_model(matrix)

    popularity = build_popularity(ratings)

    user_lookup = {
        uid: index
        for index, uid in enumerate(user_ids)
    }

    user_index = user_lookup.get(user_id)

    recommendations = recommend_with_fallback(
        model,
        matrix,
        user_index,
        product_ids,
        popularity,
        k=100,
        top_n=10
    )

    save_recommendations(
        user_id, recommendations
    )

    return load_saved_recommendations(user_id)


# Load product catalog with rating statistics
def load_product_catalog():

    query = text("""
        SELECT
            p.product_id,
            p.product_name,
            COALESCE(p.brand, 'Unknown') AS brand,
            p.category,
            COUNT(r.rating_id) AS rating_count,
            COALESCE(
                ROUND(AVG(r.rating), 2), 0
            ) AS average_rating
        FROM products p
        LEFT JOIN ratings r
            ON p.product_id = r.product_id
        GROUP BY
            p.product_id,
            p.product_name,
            p.brand,
            p.category
        ORDER BY rating_count DESC, p.product_id
    """)

    with engine.connect() as connection:

        products = connection.execute(
            query
        ).mappings().all()

    return [dict(product) for product in products]


# Reset product pagination when filters change
def reset_catalog_page():

    st.session_state["catalog_page"] = 1


# Sidebar navigation
st.sidebar.title("🌸 BeautyMatch")

st.sidebar.caption(
    "Personalized Makeup Recommendation System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "For You",
        "Explore Products",
        "Rate Products",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by PostgreSQL and Machine Learning"
)


# Home page
if page == "Home":

    st.title("🌸 Welcome to BeautyMatch")

    st.subheader(
        "Find your perfect beauty match."
    )

    st.write(
        "Discover makeup products through personalized "
        "recommendations powered by machine learning."
    )

    st.divider()

    st.header("Discover BeautyMatch")

    try:

        stats = load_database_statistics()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Makeup Products",
            f"{stats['total_products']:,}"
        )

        col2.metric(
            "Users",
            f"{stats['total_users']:,}"
        )

        col3.metric(
            "Product Ratings",
            f"{stats['total_ratings']:,}"
        )

        st.success("Database connection successful!")

    except Exception:

        st.error(
            "Unable to connect to the database."
        )

    st.divider()

    st.header("How It Works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("01. Discover")

        st.write(
            "Explore makeup products from different "
            "brands and categories."
        )

    with col2:

        st.subheader("02. Rate")

        st.write(
            "Rate products to share your beauty preferences."
        )

    with col3:

        st.subheader("03. Match")

        st.write(
            "Receive recommendations based on similar users."
        )


# Personalized recommendations page
elif page == "For You":

    st.title("🌸 Made for You")

    st.write(
        "Discover makeup products matched "
        "to your beauty preferences."
    )

    profiles = load_user_profiles()

    selected_user = st.selectbox(
        "Select your profile",
        options=list(profiles.keys()),
        format_func=lambda uid: (
            f"{uid} | {profiles[uid]} ratings"
        )
    )

    st.caption(
        "Recommendations are generated using "
        "our hybrid machine learning model."
    )

    if st.button(
        "Find My Beauty Match",
        type="primary"
    ):

        try:

            with st.spinner(
                "Finding your beauty matches..."
            ):

                results = generate_user_recommendations(
                    selected_user
                )

            st.session_state[
                "recommendation_results"
            ] = results

            st.session_state[
                "recommendation_user"
            ] = selected_user

        except Exception:

            st.session_state.pop(
                "recommendation_results", None
            )

            st.error(
                "Unable to generate recommendations."
            )

    if (
        "recommendation_results" in st.session_state
        and st.session_state.get("recommendation_user")
        == selected_user
    ):

        results = st.session_state[
            "recommendation_results"
        ]

        if results.empty:

            st.info("No recommendations available.")

        else:

            st.success(
                f"{len(results)} beauty matches found!"
            )

            st.header("Your Top Beauty Matches")

            for index in range(0, len(results), 2):

                columns = st.columns(2)

                for offset, column in enumerate(columns):

                    position = index + offset

                    if position >= len(results):
                        continue

                    product = results.iloc[position]

                    with column:

                        with st.container(border=True):

                            st.caption(
                                f"MATCH #{product['recommendation_rank']}"
                            )

                            st.subheader(
                                product["product_name"]
                            )

                            if product["method"] == "Personalized":

                                st.metric(
                                    "Predicted Rating",
                                    f"{product['predicted_rating']:.2f}/5"
                                )

                                st.caption(
                                    f"Supported by "
                                    f"{product['support']} "
                                    f"similar users"
                                )

                                st.write("✨ Personalized")

                            else:

                                st.metric(
                                    "Average Rating",
                                    f"{product['predicted_rating']:.2f}/5"
                                )

                                st.write("🌷 Popular")

            st.caption(
                "Recommendations saved to PostgreSQL."
            )


# Product exploration page
elif page == "Explore Products":

    st.title("🌷 Explore Makeup Products")

    st.write(
        "Find your favorite products, brands "
        "and beauty essentials."
    )

    products = load_product_catalog()

    search = st.text_input(
        "Search products",
        placeholder="Search makeup products...",
        key="catalog_search",
        on_change=reset_catalog_page
    )

    col1, col2, col3 = st.columns(3)

    brands = sorted({
        product["brand"]
        for product in products
    })

    categories = sorted({
        product["category"]
        for product in products
    })

    with col1:

        selected_brand = st.selectbox(
            "Brand",
            ["All Brands"] + brands,
            key="catalog_brand",
            on_change=reset_catalog_page
        )

    with col2:

        selected_category = st.selectbox(
            "Category",
            ["All Categories"] + categories,
            key="catalog_category",
            on_change=reset_catalog_page
        )

    with col3:

        sort_by = st.selectbox(
            "Sort by",
            [
                "Most Popular",
                "Highest Rated",
                "Product Name"
            ],
            key="catalog_sort",
            on_change=reset_catalog_page
        )

    filtered_products = []

    for product in products:

        if search.strip().lower() not in (
            product["product_name"].lower()
        ):
            continue

        if (
            selected_brand != "All Brands"
            and product["brand"] != selected_brand
        ):
            continue

        if (
            selected_category != "All Categories"
            and product["category"] != selected_category
        ):
            continue

        filtered_products.append(product)

    if sort_by == "Most Popular":

        filtered_products.sort(
            key=lambda p: p["rating_count"],
            reverse=True
        )

    elif sort_by == "Highest Rated":

        filtered_products.sort(
            key=lambda p: (
                p["average_rating"],
                p["rating_count"]
            ),
            reverse=True
        )

    else:

        filtered_products.sort(
            key=lambda p: p["product_name"].lower()
        )

    st.divider()

    st.caption(
        f"{len(filtered_products):,} products found"
    )

    if not filtered_products:

        st.info(
            "No products match your search."
        )

    else:

        page_size = 12

        total_pages = (
            len(filtered_products) + page_size - 1
        ) // page_size

        if (
            "catalog_page" not in st.session_state
            or st.session_state["catalog_page"] > total_pages
        ):

            st.session_state["catalog_page"] = 1

        current_page = st.selectbox(
            "Page",
            options=range(1, total_pages + 1),
            key="catalog_page"
        )

        start = (current_page - 1) * page_size
        end = start + page_size

        visible_products = filtered_products[start:end]

        for index in range(
            0, len(visible_products), 2
        ):

            columns = st.columns(2)

            for offset, column in enumerate(columns):

                position = index + offset

                if position >= len(visible_products):
                    continue

                product = visible_products[position]

                with column:

                    with st.container(border=True):

                        st.caption(
                            f"{product['brand']} | "
                            f"{product['category']}"
                        )

                        st.text(
                            product["product_name"]
                        )

                        if product["rating_count"] > 0:

                            st.metric(
                                "Average Rating",
                                f"{product['average_rating']:.2f}/5"
                            )

                        else:

                            st.write("Not rated yet")

                        st.caption(
                            f"{product['rating_count']} ratings"
                        )

        st.caption(
            f"Page {current_page} of {total_pages}"
        )


# Product rating page
elif page == "Rate Products":

    st.title("Rate Products")

    st.info("This feature is under development.")


# Model performance page
elif page == "Model Performance":

    st.title("Model Performance")

    st.info("This feature is under development.")


# Footer
st.divider()

st.caption(
    "BeautyMatch | Database and Machine Learning Integration Project"
)
