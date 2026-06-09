import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Gaussian Mixture Model",
    page_icon="🔵",
    layout="wide"
)

# =====================================
# TITLE
# =====================================

st.title("🔵 Gaussian Mixture Model (GMM)")

st.markdown("""
Customer Segmentation using Gaussian Mixture Models
""")

st.markdown("---")

# =====================================
# FILE UPLOADER
# =====================================

uploaded_file = st.file_uploader(
    "Upload Mall_Customers.csv",
    type=["csv"]
)

if uploaded_file is not None:

    # =====================================
    # LOAD DATA
    # =====================================

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # =====================================
    # FEATURE SELECTION
    # =====================================

    X = df.iloc[:, [3,4]].values

    # =====================================
    # SCALING
    # =====================================

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # =====================================
    # NUMBER OF COMPONENTS
    # =====================================

    st.markdown("---")

    n_components = st.slider(
        "Select Number of Components",
        min_value=2,
        max_value=10,
        value=5
    )

    # =====================================
    # TRAIN MODEL
    # =====================================

    if st.button(
        "Run GMM",
        use_container_width=True
    ):

        gmm = GaussianMixture(
            n_components=n_components,
            random_state=42
        )

        gmm.fit(X_scaled)

        clusters = gmm.predict(
            X_scaled
        )

        df["Cluster"] = clusters

        # =====================================
        # CLUSTER VISUALIZATION
        # =====================================

        st.markdown("---")

        st.subheader(
            "Cluster Visualization"
        )

        fig1, ax1 = plt.subplots(
            figsize=(10,6)
        )

        sns.scatterplot(

            x=X_scaled[:,0],

            y=X_scaled[:,1],

            hue=clusters,

            palette="Set1",

            s=100,

            ax=ax1
        )

        ax1.set_title(
            "Gaussian Mixture Clustering"
        )

        ax1.set_xlabel(
            "Annual Income (Scaled)"
        )

        ax1.set_ylabel(
            "Spending Score (Scaled)"
        )

        st.pyplot(fig1)

        # =====================================
        # CLUSTER COUNTS
        # =====================================

        st.markdown("---")

        st.subheader(
            "Customers per Cluster"
        )

        cluster_counts = df[
            "Cluster"
        ].value_counts()

        st.dataframe(
            cluster_counts
        )

        st.bar_chart(
            cluster_counts
        )

        # =====================================
        # CLUSTER STATISTICS
        # =====================================

        st.markdown("---")

        st.subheader(
            "Cluster Statistics"
        )

        cluster_stats = df.groupby(
            "Cluster"
        ).mean(
            numeric_only=True
        )

        st.dataframe(
            cluster_stats
        )

        # =====================================
        # CLUSTER PROBABILITIES
        # =====================================

        st.markdown("---")

        st.subheader(
            "Cluster Membership Probabilities"
        )

        probabilities = gmm.predict_proba(
            X_scaled
        )

        prob_df = pd.DataFrame(
            probabilities
        )

        st.dataframe(
            prob_df.head()
        )

        # =====================================
        # NEW CUSTOMER
        # =====================================

        st.markdown("---")

        st.subheader(
            "Predict Customer Cluster"
        )

        income = st.number_input(
            "Annual Income (k$)",
            min_value=0.0,
            value=50.0
        )

        spending = st.number_input(
            "Spending Score",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        if st.button(
            "Predict Cluster",
            key="predict_cluster"
        ):

            customer = np.array([
                [income, spending]
            ])

            customer_scaled = scaler.transform(
                customer
            )

            predicted_cluster = gmm.predict(
                customer_scaled
            )

            probabilities = gmm.predict_proba(
                customer_scaled
            )

            st.success(
                f"Predicted Cluster: {predicted_cluster[0]}"
            )

            st.write(
                "Cluster Probabilities"
            )

            st.dataframe(
                pd.DataFrame(
                    probabilities,
                    columns=[
                        f"Cluster {i}"
                        for i in range(
                            n_components
                        )
                    ]
                )
            )

        # =====================================
        # DATASET OUTPUT
        # =====================================

        st.markdown("---")

        st.subheader(
            "Clustered Dataset"
        )

        st.dataframe(
            df.head(20)
        )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info(
    """
    Gaussian Mixture Model (GMM)

    Features:
    • Annual Income
    • Spending Score

    Advantages:
    • Soft Clustering
    • Probability-Based Clustering
    • More Flexible than K-Means

    Output:
    • Cluster Labels
    • Membership Probabilities
    """
)