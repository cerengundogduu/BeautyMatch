
# BeautyMatch — System Architecture

## Project Information

- **Project:** BeautyMatch
- **Course:** Database Management System
- **Project Topic:** Database and Machine Learning Integration
- **Author:** Ceren Gündoğdu
- **Architecture Type:** Single-Machine Architecture

## System Architecture Diagram

```mermaid
flowchart TD

    USER["User / Web Browser"]

    subgraph HOST["Local Machine — macOS"]

        subgraph UI["Presentation Layer"]
            APP["Streamlit Interface — app.py"]
            HOME["Home"]
            FORYOU["For You"]
            EXPLORE["Explore Products"]
            RATE["Rate Products"]
            PERF["Model Performance"]

            APP --- HOME
            APP --- FORYOU
            APP --- EXPLORE
            APP --- RATE
            APP --- PERF
        end

        subgraph ML["Application and Machine Learning Layer"]
            REC["Recommendation Engine — recommender.py"]
            MATRIX["CSR Sparse User-Product Matrix"]
            KNN["User-Based kNN — Cosine Similarity"]
            HYBRID["Hybrid Recommendation Strategy"]
            PERSONAL["Personalized Recommendations"]
            POPULAR["Popularity-Based Fallback"]
            SAVE["save_recommendations.py"]

            REC --> MATRIX
            MATRIX --> KNN
            KNN --> HYBRID
            REC -->|"Product popularity"| HYBRID
            HYBRID --> PERSONAL
            HYBRID --> POPULAR
            PERSONAL --> SAVE
            POPULAR --> SAVE
        end

        subgraph DATA["Data Preparation Layer"]
            RAW["Amazon Beauty Dataset"]
            PREP["prepare_data.py"]
            IMPORT["import_data.py"]

            RAW --> PREP
            PREP -->|"Cleaned data"| IMPORT
        end

        subgraph EVAL["Evaluation and Benchmark Layer"]
            EVALUATE["evaluate.py"]
            FINAL["evaluate_final.py"]
            BENCH["benchmark.py"]
            METRICS["model_metrics.json"]

            EVALUATE --> FINAL
            FINAL --> METRICS
        end

        CONNECTION["Database Integration — database.py"]

        subgraph DOCKER["Docker Container — beautymatch-db"]
            DB[("PostgreSQL 16")]

            USERS["users"]
            PRODUCTS["products"]
            RATINGS["ratings"]
            RECOMMENDATIONS["recommendations"]

            DB --- USERS
            DB --- PRODUCTS
            DB --- RATINGS
            DB --- RECOMMENDATIONS
        end

        VOLUME[("Persistent Docker Volume")]

        DB --- VOLUME

    end

    USER <-->|"HTTP / WebSocket - Port 8501"| APP

    FORYOU -->|"Generate recommendations"| REC
    SAVE -->|"Save and retrieve recommendations"| CONNECTION
    SAVE -->|"Recommendation results"| FORYOU

    REC <-->|"Load rating data"| CONNECTION

    HOME -->|"Database statistics"| CONNECTION
    EXPLORE -->|"Product catalog"| CONNECTION
    RATE -->|"Profiles and ratings"| CONNECTION

    IMPORT -->|"Insert processed records"| CONNECTION

    EVALUATE --> REC
    FINAL --> REC
    BENCH --> REC
    BENCH --> SAVE

    METRICS -->|"Evaluation results"| PERF

    CONNECTION <-->|"SQLAlchemy / Psycopg2 - TCP/IP - 5433 to 5432"| DB

    classDef presentation fill:#F2DCE3,stroke:#C47795,color:#753A53
    classDef machinelearning fill:#FFF0E8,stroke:#C47795,color:#753A53
    classDef database fill:#E6D4DF,stroke:#A24C70,color:#753A53
    classDef preparation fill:#FFF8F5,stroke:#C47795,color:#753A53
    classDef evaluation fill:#F8E5EB,stroke:#C47795,color:#753A53

    class APP,HOME,FORYOU,EXPLORE,RATE,PERF presentation
    class REC,MATRIX,KNN,HYBRID,PERSONAL,POPULAR,SAVE machinelearning
    class DB,USERS,PRODUCTS,RATINGS,RECOMMENDATIONS,VOLUME,CONNECTION database
    class RAW,PREP,IMPORT preparation
    class EVALUATE,FINAL,BENCH,METRICS evaluation
```

## Architecture Description

BeautyMatch uses a single-machine architecture. The Streamlit application,
machine learning components, and PostgreSQL database operate on the same
physical computer.

PostgreSQL runs inside a Docker container, while the Python application
runs in a local virtual environment.

### 1. Presentation Layer

The presentation layer consists of five Streamlit pages:

- Home
- For You
- Explore Products
- Rate Products
- Model Performance

Users interact with the application through a web browser.

### 2. Application and Machine Learning Layer

The recommendation engine retrieves rating data directly from PostgreSQL.

A CSR sparse user-product matrix is constructed, and a user-based kNN
model uses cosine similarity to identify similar users.

The hybrid strategy combines personalized recommendations with
popularity-based recommendations when necessary.

Generated recommendations are stored in PostgreSQL and retrieved
for presentation in the user interface.

### 3. Data Preparation Layer

The Amazon Beauty dataset is processed using prepare_data.py.

Makeup-related product information and user ratings are cleaned,
filtered, and imported into PostgreSQL using import_data.py.

This process is separate from live recommendation generation.

### 4. Database Layer

PostgreSQL 16 runs inside the beautymatch-db Docker container.

The database contains four main tables:

- users
- products
- ratings
- recommendations

A persistent Docker volume preserves database records between sessions.

### 5. Evaluation and Benchmark Layer

The evaluation scripts compare personalized, popularity-based,
and hybrid recommendation approaches.

Evaluation metrics are stored in model_metrics.json and displayed
on the Model Performance page.

The benchmark script measures processing time and sparse matrix
storage efficiency.

The recorded evaluation and benchmark results are based on the
original processed dataset.

## Communication Protocols

| Connection | Protocol or Method |
|---|---|
| Web Browser - Streamlit | HTTP / WebSocket |
| Streamlit - Recommendation Engine | Python function calls |
| Python - PostgreSQL | SQLAlchemy / Psycopg2 |
| Database Network Connection | PostgreSQL protocol over TCP/IP |
| Evaluation Results - Streamlit | Local JSON file |
| PostgreSQL - Docker Volume | Persistent local storage |

## Network Configuration

| Component | Address or Port |
|---|---|
| Streamlit | 127.0.0.1:8501 |
| PostgreSQL Host Port | 5433 |
| PostgreSQL Container Port | 5432 |
| Database Name | beautymatch |
| Docker Container | beautymatch-db |

## Deployment Model

BeautyMatch is a local, single-machine application rather than a
distributed system.

The application and database communicate through local network
connections. Docker provides database isolation and persistent storage.

This architecture is suitable for an academic prototype and can
be extended to a distributed or cloud-based architecture in the future.

---

BeautyMatch — Database Management System Project, 2026.
