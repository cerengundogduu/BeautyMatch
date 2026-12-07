
import json
from pathlib import Path

import altair as alt
import pandas as pd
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


# --------------------------------------------------
# Database functions
# --------------------------------------------------

def load_database_statistics():

    query = text("""
        SELECT
            (SELECT COUNT(*) FROM users) AS total_users,
            (SELECT COUNT(*) FROM products) AS total_products,
            (SELECT COUNT(*) FROM ratings) AS total_ratings
    """)

    with engine.connect() as connection:
        result = connection.execute(query).mappings().one()

    return dict(result)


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
        users = connection.execute(query).mappings().all()

    return {
        row["user_id"]: row["rating_count"]
        for row in users
    }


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
        user_id,
        recommendations
    )

    return load_saved_recommendations(user_id)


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
        ORDER BY
            rating_count DESC,
            p.product_id
    """)

    with engine.connect() as connection:
        products = connection.execute(
            query
        ).mappings().all()

    return [
        dict(product)
        for product in products
    ]


def reset_catalog_page():

    st.session_state["catalog_page"] = 1


def matches_search(product_name, search):

    words = search.casefold().split()

    normalized_name = product_name.casefold()

    return all(
        word in normalized_name
        for word in words
    )


def create_user_profile(username):

    user_id = "USER_" + username.strip()

    query = text("""
        INSERT INTO users (user_id)
        VALUES (:user_id)
        ON CONFLICT (user_id) DO NOTHING
    """)

    with engine.begin() as connection:

        result = connection.execute(
            query,
            {"user_id": user_id}
        )

    return user_id, result.rowcount == 1


def save_product_rating(user_id, product_id, rating):

    if not user_id.startswith("USER_"):
        raise ValueError(
            "Only demo profiles can rate products."
        )

    if rating not in [1, 2, 3, 4, 5]:
        raise ValueError(
            "Rating must be between 1 and 5."
        )

    rating_query = text("""
        INSERT INTO ratings (
            user_id,
            product_id,
            rating,
            reviewed_at
        )
        VALUES (
            :user_id,
            :product_id,
            :rating,
            CURRENT_TIMESTAMP
        )
        ON CONFLICT (user_id, product_id)
        DO UPDATE SET
            rating = EXCLUDED.rating,
            reviewed_at = CURRENT_TIMESTAMP
    """)

    delete_query = text("""
        DELETE FROM recommendations
        WHERE user_id = :user_id
    """)

    with engine.begin() as connection:

        connection.execute(
            rating_query,
            {
                "user_id": user_id,
                "product_id": product_id,
                "rating": int(rating)
            }
        )

        connection.execute(
            delete_query,
            {"user_id": user_id}
        )


def load_user_rating_history(user_id):

    query = text("""
        SELECT
            p.product_name,
            COALESCE(p.brand, 'Unknown') AS brand,
            r.rating,
            r.reviewed_at
        FROM ratings r
        INNER JOIN products p
            ON r.product_id = p.product_id
        WHERE r.user_id = :user_id
        ORDER BY r.reviewed_at DESC
    """)

    with engine.connect() as connection:

        results = connection.execute(
            query,
            {"user_id": user_id}
        ).mappings().all()

    return [
        dict(row)
        for row in results
    ]


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------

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


# --------------------------------------------------
# Home page
# --------------------------------------------------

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

        statistics = load_database_statistics()

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Makeup Products",
                f"{statistics['total_products']:,}"
            )

        with col2:

            st.metric(
                "Users",
                f"{statistics['total_users']:,}"
            )

        with col3:

            st.metric(
                "Product Ratings",
                f"{statistics['total_ratings']:,}"
            )

        st.success(
            "Database connection successful!"
        )

    except Exception as error:

        st.error(
            "Unable to connect to the database."
        )

        st.caption(str(error))

    st.divider()

    st.header("How It Works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("01. Discover")

        st.write(
            "Explore makeup products, brands "
            "and beauty categories."
        )

    with col2:

        st.subheader("02. Rate")

        st.write(
            "Create your profile and rate "
            "your favorite makeup products."
        )

    with col3:

        st.subheader("03. Match")

        st.write(
            "Receive personalized beauty "
            "recommendations based on your preferences."
        )


# --------------------------------------------------
# For You page
# --------------------------------------------------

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
            f"{uid.removeprefix('USER_')} | "
            f"{profiles[uid]} ratings"
        )
    )

    st.caption(
        "Recommendations are generated using a hybrid "
        "recommendation system combining collaborative "
        "filtering and product popularity."
    )

    if selected_user is not None:

        if profiles[selected_user] == 0:

            st.info(
                "Welcome! Popular products will be "
                "recommended until you rate products."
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

            except Exception as error:

                st.session_state.pop(
                    "recommendation_results",
                    None
                )

                st.session_state.pop(
                    "recommendation_user",
                    None
                )

                st.error(
                    "Unable to generate recommendations."
                )

                st.caption(str(error))

        if (
            "recommendation_results" in st.session_state
            and st.session_state.get(
                "recommendation_user"
            ) == selected_user
        ):

            results = st.session_state[
                "recommendation_results"
            ]

            if results.empty:

                st.info(
                    "No recommendations are available."
                )

            else:

                st.success(
                    f"{len(results)} beauty matches found!"
                )

                st.divider()

                st.header("Your Top Beauty Matches")

                columns = st.columns(2)

                for index, (_, product) in enumerate(
                    results.iterrows()
                ):

                    with columns[index % 2]:

                        with st.container(
                            border=True,
                            height=300
                        ):

                            st.caption(
                                f"MATCH #{product['recommendation_rank']}"
                            )

                            st.subheader(
                                product["product_name"]
                            )

                            method = str(
                                product["method"]
                            ).casefold()

                            if method == "personalized":

                                st.metric(
                                    "Predicted Rating",
                                    f"{float(product['predicted_rating']):.2f}/5"
                                )

                                st.caption(
                                    f"Supported by "
                                    f"{int(product['support'])} "
                                    f"similar users"
                                )

                                st.write(
                                    "✨ Personalized"
                                )

                            else:

                                st.metric(
                                    "Average Rating",
                                    f"{float(product['predicted_rating']):.2f}/5"
                                )

                                st.write("🌷 Popular")

                st.caption(
                    "Recommendations saved to PostgreSQL."
                )


# --------------------------------------------------
# Explore Products page
# --------------------------------------------------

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

        sort_option = st.selectbox(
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

        if not matches_search(
            product["product_name"],
            search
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

    if sort_option == "Most Popular":

        filtered_products.sort(
            key=lambda product: product["rating_count"],
            reverse=True
        )

    elif sort_option == "Highest Rated":

        filtered_products.sort(
            key=lambda product: (
                product["average_rating"],
                product["rating_count"]
            ),
            reverse=True
        )

    else:

        filtered_products.sort(
            key=lambda product: (
                product["product_name"].casefold()
            )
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
            or st.session_state["catalog_page"] < 1
        ):

            st.session_state["catalog_page"] = 1

        current_page = st.selectbox(
            "Page",
            options=list(range(1, total_pages + 1)),
            key="catalog_page"
        )

        start_index = (
            current_page - 1
        ) * page_size

        end_index = start_index + page_size

        page_products = filtered_products[
            start_index:end_index
        ]

        columns = st.columns(2)

        for index, product in enumerate(
            page_products
        ):

            with columns[index % 2]:

                with st.container(
                    border=True,
                    height=300
                ):

                    st.caption(
                        f"{product['brand']} | "
                        f"{product['category']}"
                    )

                    st.write(
                        product["product_name"]
                    )

                    if product["rating_count"] > 0:

                        st.metric(
                            "Average Rating",
                            f"{float(product['average_rating']):.2f}/5"
                        )

                    else:

                        st.write(
                            "Not rated yet"
                        )

                    st.caption(
                        f"{product['rating_count']} ratings"
                    )

        st.caption(
            f"Page {current_page} of {total_pages}"
        )


# --------------------------------------------------
# Rate Products page
# --------------------------------------------------

elif page == "Rate Products":

    st.title("⭐ Rate Products")

    st.write(
        "Share your beauty preferences "
        "and get better recommendations."
    )

    st.caption(
        "Demo profiles are used for this academic project."
    )

    if "rating_saved_message" in st.session_state:

        st.success(
            st.session_state.pop(
                "rating_saved_message"
            )
        )

        st.info(
            "Visit For You to generate "
            "updated recommendations."
        )

    st.header("Create Your Profile")

    with st.form("create_profile_form"):

        username = st.text_input(
            "Choose a unique username",
            max_chars=30
        )

        create_profile_button = st.form_submit_button(
            "Create Profile",
            type="primary"
        )

    if create_profile_button:

        clean_username = username.strip()

        if not clean_username:

            st.warning(
                "Please enter a username."
            )

        elif not all(
            character.isalnum() or character == "_"
            for character in clean_username
        ):

            st.warning(
                "Use only letters, numbers "
                "and underscores."
            )

        else:

            try:

                user_id, created = create_user_profile(
                    clean_username
                )

                if created:

                    st.success(
                        f"Profile created: {clean_username}"
                    )

                    st.session_state[
                        "rating_user"
                    ] = user_id

                else:

                    st.warning(
                        "This username already exists."
                    )

            except Exception as error:

                st.error(
                    "Unable to create the profile."
                )

                st.caption(str(error))

    st.divider()

    st.header("Rate a Makeup Product")

    profiles = load_user_profiles()

    demo_profiles = [
        user_id
        for user_id in profiles
        if user_id.startswith("USER_")
    ]

    if not demo_profiles:

        st.info(
            "Create your own profile to start "
            "rating makeup products."
        )

    else:

        if (
            "rating_user" not in st.session_state
            or st.session_state["rating_user"]
            not in demo_profiles
        ):

            st.session_state[
                "rating_user"
            ] = demo_profiles[0]

        selected_user = st.selectbox(
            "Select your profile",
            options=demo_profiles,
            format_func=lambda uid: (
                f"{uid.removeprefix('USER_')} | "
                f"{profiles[uid]} ratings"
            ),
            key="rating_user"
        )

        products = load_product_catalog()

        product_search = st.text_input(
            "Search for a product to rate",
            placeholder="Example: NYX lipstick"
        )

        matching_products = [
            product
            for product in products
            if matches_search(
                product["product_name"],
                product_search
            )
        ]

        if not matching_products:

            st.info(
                "No matching products found."
            )

        else:

            product_lookup = {
                product["product_id"]: product
                for product in matching_products
            }

            selected_product_id = st.selectbox(
                "Select a makeup product",
                options=list(product_lookup.keys()),
                format_func=lambda product_id: (
                    product_lookup[product_id][
                        "product_name"
                    ]
                )
            )

            if selected_product_id is not None:

                selected_product = product_lookup[
                    selected_product_id
                ]

                st.caption(
                    f"{selected_product['brand']} | "
                    f"{selected_product['category']}"
                )

                rating = st.radio(
                    "Your Rating",
                    options=[1, 2, 3, 4, 5],
                    index=4,
                    horizontal=True,
                    format_func=lambda value: (
                        "⭐" * value
                    )
                )

                if st.button(
                    "Save My Rating",
                    type="primary"
                ):

                    try:

                        save_product_rating(
                            selected_user,
                            selected_product_id,
                            rating
                        )

                        st.session_state.pop(
                            "recommendation_results",
                            None
                        )

                        st.session_state.pop(
                            "recommendation_user",
                            None
                        )

                        st.session_state[
                            "rating_saved_message"
                        ] = (
                            "Your rating has been "
                            "saved successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            "Unable to save your rating."
                        )

                        st.caption(str(error))

        st.divider()

        st.header("Your Rating History")

        history = load_user_rating_history(
            selected_user
        )

        if history:

            st.metric(
                "Products Rated",
                len(history)
            )

            history_df = pd.DataFrame(history)

            history_df["rating"] = (
                history_df["rating"].map(
                    lambda value: (
                        "★" * int(value)
                        + "☆" * (5 - int(value))
                    )
                )
            )

            history_df["reviewed_at"] = (
                pd.to_datetime(
                    history_df["reviewed_at"],
                    utc=True
                )
                .dt.tz_convert("Europe/Istanbul")
                .dt.strftime("%d.%m.%Y %H:%M")
            )

            history_df = history_df.rename(
                columns={
                    "product_name": "Product Name",
                    "brand": "Brand",
                    "rating": "Rating",
                    "reviewed_at": "Rating Date"
                }
            )

            st.dataframe(
                history_df,
                hide_index=True
            )

        else:

            st.info(
                "You have not rated any products yet."
            )


# --------------------------------------------------
# Model Performance page
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Explore the evaluation results and "
        "performance of the BeautyMatch "
        "recommendation system."
    )

    metrics_path = (
        Path(__file__).resolve().parent
        / "model_metrics.json"
    )

    try:

        with open(
            metrics_path,
            "r",
            encoding="utf-8"
        ) as file:

            metrics = pd.DataFrame(
                json.load(file)
            )

        hybrid = metrics.loc[
            metrics["method"].str.casefold()
            == "hybrid"
        ].iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Precision@10",
                f"{hybrid['precision']:.2%}"
            )

        with col2:

            st.metric(
                "Recall@10",
                f"{hybrid['recall']:.2%}"
            )

        with col3:

            st.metric(
                "F1-score@10",
                f"{hybrid['f1_score']:.2%}"
            )

        with col4:

            st.metric(
                "Coverage",
                f"{hybrid['coverage']:.2%}"
            )

        st.caption(
            f"Evaluated users: "
            f"{int(hybrid['evaluated_users']):,} | "
            "k = 100 | Top 10 recommendations"
        )

        st.divider()

        # Model comparison

        st.header("Model Comparison")

        chart_data = metrics.set_index(
            "method"
        )[
            [
                "precision",
                "recall",
                "f1_score"
            ]
        ] * 100

        chart_data.columns = [
            "Precision",
            "Recall",
            "F1-score"
        ]

        st.bar_chart(
            chart_data,
            color=[
                "#C47795",
                "#A24C70",
                "#DEB7C8"
            ],
            stack=False,
            y_label="Performance (%)"
        )

        # Detailed results

        st.header("Detailed Results")

        display_metrics = metrics.copy()

        for column in [
            "precision",
            "recall",
            "f1_score",
            "coverage"
        ]:

            display_metrics[column] = (
                display_metrics[column].map(
                    lambda value: f"{value:.2%}"
                )
            )

        display_metrics["execution_time"] = (
            display_metrics[
                "execution_time"
            ].round(4)
        )

        display_metrics = display_metrics.rename(
            columns={
                "method": "Method",
                "evaluated_users": "Evaluated Users",
                "precision": "Precision@10",
                "recall": "Recall@10",
                "f1_score": "F1-score@10",
                "coverage": "Coverage",
                "execution_time": "Time (seconds)"
            }
        )

        st.dataframe(
            display_metrics,
            hide_index=True
        )

        # Coverage comparison

        st.header("Coverage Comparison")

        coverage_data = metrics[
            ["method", "coverage"]
        ].copy()

        coverage_data["coverage"] *= 100

        coverage_data["label"] = (
            coverage_data["coverage"].map(
                lambda value: f"{value:.2f}%"
            )
        )

        coverage_base = alt.Chart(
            coverage_data
        ).encode(

            x=alt.X(
                "method:N",
                title="Recommendation Method",
                axis=alt.Axis(
                    labelAngle=0
                )
            ),

            y=alt.Y(
                "coverage:Q",
                title="Coverage (%)",
                scale=alt.Scale(
                    domain=[0, 100],
                    nice=False
                ),
                axis=alt.Axis(
                    values=[0, 25, 50, 75, 100],
                    labelExpr="datum.value + '%'"
                )
            )
        )

        coverage_bars = coverage_base.mark_bar(
            color="#C47795",
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5
        ).encode(

            tooltip=[
                alt.Tooltip(
                    "method:N",
                    title="Method"
                ),
                alt.Tooltip(
                    "label:N",
                    title="Coverage"
                )
            ]
        )

        coverage_labels = coverage_base.mark_text(
            dy=15,
            color="#FFFFFF",
            fontSize=13,
            fontWeight="bold"
        ).encode(
            text="label:N"
        )

        st.altair_chart(
            (
                coverage_bars + coverage_labels
            ).properties(
                height=300
            )
        )

        st.caption(
            "Coverage measures the proportion of "
            "evaluated users receiving recommendations."
        )

        st.divider()

        # Memory efficiency

        st.header("Memory Efficiency")

        st.caption(
            "Recorded benchmark results "
            "from the original dataset."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Dense Matrix",
                "141.72 MB"
            )

        with col2:

            st.metric(
                "Sparse Matrix",
                "0.3783 MB"
            )

        with col3:

            st.metric(
                "Memory Reduction",
                "99.73%"
            )

        memory_data = pd.DataFrame({
            "Matrix Type": [
                "Dense Matrix",
                "Sparse Matrix"
            ],
            "Memory (MB)": [
                141.72,
                0.3783
            ],
            "Label": [
                "141.72 MB",
                "0.3783 MB"
            ]
        })

        memory_base = alt.Chart(
            memory_data
        ).encode(

            x=alt.X(
                "Memory (MB):Q",
                title="Memory Usage (MB)",
                scale=alt.Scale(
                    domain=[0, 160],
                    nice=False
                ),
                axis=alt.Axis(
                    values=[0, 40, 80, 120, 160]
                )
            ),

            y=alt.Y(
                "Matrix Type:N",
                title=None,
                sort=[
                    "Dense Matrix",
                    "Sparse Matrix"
                ]
            )
        )

        memory_bars = memory_base.mark_bar(
            color="#C47795",
            cornerRadiusEnd=5,
            size=45
        ).encode(

            tooltip=[
                alt.Tooltip(
                    "Matrix Type:N",
                    title="Matrix Type"
                ),
                alt.Tooltip(
                    "Label:N",
                    title="Memory Usage"
                )
            ]
        )

        memory_labels = memory_base.mark_text(
            align="left",
            baseline="middle",
            dx=8,
            color="#753A53",
            fontSize=13,
            fontWeight="bold"
        ).encode(
            text="Label:N"
        )

        st.altair_chart(
            (
                memory_bars + memory_labels
            ).properties(
                height=180
            )
        )

        st.caption(
            "Dense memory represents theoretical "
            "float32 matrix storage. Sparse memory "
            "represents CSR storage arrays. These "
            "values do not represent total application "
            "RAM usage."
        )

        st.divider()

        # Model information

        st.header("Model Information")

        st.markdown("""
- **Algorithm:** User-based k-Nearest Neighbors (kNN)
- **Similarity Metric:** Cosine Similarity
- **Number of Neighbors:** 100
- **Score Adjustment:** Support-based Shrinkage
- **Data Structure:** CSR Sparse Matrix
- **Fallback Strategy:** Popularity-based Recommendations
- **Database:** PostgreSQL
- **Relevant Ratings:** 4 and 5 Stars
- **Training Ratings:** 34,010
- **Test Ratings:** 6,526
- **Original Dataset Sparsity:** 99.89%
        """)

        # Evaluation notes

        st.header("Evaluation Notes")

        st.info(
            "The hybrid recommendation system combines "
            "personalized recommendations with popular "
            "products to address the cold-start problem "
            "and improve recommendation availability."
        )

        st.warning(
            "The dataset is highly sparse, which limits "
            "recommendation accuracy. Coverage measures "
            "recommendation availability, not accuracy. "
            "The same held-out data was used for parameter "
            "selection and model comparison, so these "
            "results are not an independent final test."
        )

        st.caption(
            "Evaluation and benchmark results are based "
            "on the original dataset and are not "
            "recalculated after new user ratings."
        )

    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError
    ) as error:

        st.error(
            "Unable to load model evaluation results."
        )

        st.info(
            "Check the model_metrics.json file."
        )

        st.caption(str(error))


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "BeautyMatch | "
    "Database and Machine Learning Integration Project"
)
