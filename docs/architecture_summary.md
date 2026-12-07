
# BeautyMatch — System Architecture Overview

**Course:** Database Management System

**Author:** Ceren Gündoğdu

**Architecture Type:** Single-Machine Architecture

## Architecture Diagram

```mermaid
flowchart TD

    USER["User / Web Browser"]

    subgraph HOST["Local Machine - macOS"]

        APP["Presentation Layer
        Streamlit - app.py"]

        DATA["Amazon Beauty Dataset"]

        PREP["Data Preparation and Import
        prepare_data.py / import_data.py"]

        REC["Hybrid Recommendation Engine
        recommender.py"]

        MODEL["CSR Sparse Matrix
        kNN and Cosine Similarity
        Popularity Fallback"]

        SAVE["Recommendation Storage
        save_recommendations.py"]

        CON["Database Integration
        SQLAlchemy / Psycopg2"]

        EVAL["Model Evaluation
        and Benchmark"]

        METRICS["model_metrics.json"]

        subgraph DOCKER["Docker Container"]
            DB[("PostgreSQL 16
            users / products
            ratings / recommendations")]
        end

        VOL[("Persistent Docker Volume")]

        APP -->|"Python function calls"| REC

        REC --> MODEL

        MODEL --> SAVE

        SAVE -->|"Recommendation results"| APP

        APP <--> CON

        REC <-->|"Rating data"| CON

        SAVE <--> CON

        DATA --> PREP

        PREP --> CON

        CON <-->|"TCP/IP - 5433 to 5432"| DB

        DB --- VOL

        EVAL --> REC

        EVAL --> METRICS

        METRICS --> APP

    end

    USER <-->|"HTTP / WebSocket - Port 8501"| APP

    classDef pink fill:#F2DCE3,stroke:#C47795,color:#753A53
    classDef cream fill:#FFF8F5,stroke:#C47795,color:#753A53
    classDef database fill:#E6D4DF,stroke:#A24C70,color:#753A53

    class APP,REC,MODEL,SAVE pink
    class USER,DATA,PREP,EVAL,METRICS cream
    class DB,VOL,CON database
```

## Figure Description

Figure 1. BeautyMatch single-machine system architecture.

The architecture integrates a Streamlit user interface, a Python-based
hybrid recommendation engine, and a PostgreSQL database running inside
a Docker container.

The recommendation engine retrieves user ratings directly from PostgreSQL,
processes them using a CSR sparse matrix and the kNN algorithm, and stores
generated recommendations back in the database.

The system uses HTTP and WebSocket communication between the browser
and Streamlit, and the PostgreSQL protocol over TCP/IP for database
communication.

All components operate on a single physical machine.

---

BeautyMatch - Database Management System Project, 2026.
