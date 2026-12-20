
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Smart Retail Analytics & Sales Prediction")
st.write("Data Science Internship Portfolio Project")

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Retail CSV or Excel File",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset loaded successfully!")

        st.header("1. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.dataframe(df.head(20), use_container_width=True)

        st.header("2. Data Cleaning")

        df = df.drop_duplicates()

        df["Quantity"] = pd.to_numeric(
            df["Quantity"], errors="coerce"
        )

        df["UnitPrice"] = pd.to_numeric(
            df["UnitPrice"], errors="coerce"
        )

        df["InvoiceDate"] = pd.to_datetime(
            df["InvoiceDate"], errors="coerce"
        )

        df = df.dropna(
            subset=["Quantity", "UnitPrice", "InvoiceDate"]
        )

        df = df[
            (df["Quantity"] > 0) &
            (df["UnitPrice"] > 0)
        ].copy()

        df["Revenue"] = df["Quantity"] * df["UnitPrice"]

        st.success("Data cleaning completed!")

        st.header("3. Business Analytics")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Revenue",
            f"£{df['Revenue'].sum():,.2f}"
        )

        if "InvoiceNo" in df.columns:
            c2.metric(
                "Total Orders",
                df["InvoiceNo"].nunique()
            )

        if "CustomerID" in df.columns:
            c3.metric(
                "Total Customers",
                df["CustomerID"].nunique()
            )

        st.subheader("Monthly Sales Trend")

        monthly_sales = (
            df.set_index("InvoiceDate")
            .resample("MS")["Revenue"]
            .sum()
        )

        st.line_chart(monthly_sales)

        st.subheader("Top 10 Products")

        if "Description" in df.columns:

            products = (
                df.groupby("Description")["Revenue"]
                .sum()
                .nlargest(10)
            )

            st.bar_chart(products)

        st.header("4. Customer Segmentation")

        if "CustomerID" in df.columns:

            customer_df = df.dropna(
                subset=["CustomerID"]
            ).copy()

            reference_date = (
                customer_df["InvoiceDate"].max()
                + pd.Timedelta(days=1)
            )

            rfm = customer_df.groupby("CustomerID").agg(
                Recency=("InvoiceDate",
                         lambda x: (reference_date-x.max()).days),
                Frequency=("InvoiceNo", "nunique"),
                Monetary=("Revenue", "sum")
            )

            rfm = rfm[
                (rfm["Monetary"] > 0) &
                (rfm["Frequency"] > 0)
            ].copy()

            if len(rfm) >= 3:

                features = np.log1p(rfm)

                scaler = StandardScaler()
                scaled = scaler.fit_transform(features)

                model = KMeans(
                    n_clusters=3,
                    random_state=42,
                    n_init=10
                )

                rfm["Segment"] = model.fit_predict(scaled)

                st.dataframe(rfm.head(20))

                st.bar_chart(
                    rfm["Segment"].value_counts().sort_index()
                )

            else:
                st.info("Not enough customers for segmentation.")

        st.header("5. Sales Forecasting")

        monthly = monthly_sales.reset_index()

        if len(monthly) >= 4:

            monthly["MonthNumber"] = np.arange(len(monthly))

            X = monthly[["MonthNumber"]]
            y = monthly["Revenue"]

            model = LinearRegression()
            model.fit(X, y)

            future = pd.DataFrame({
                "MonthNumber": np.arange(
                    len(monthly), len(monthly) + 3
                )
            })

            predictions = model.predict(future)

            forecast = pd.DataFrame({
                "Future Month": pd.date_range(
                    monthly["InvoiceDate"].max()
                    + pd.offsets.MonthBegin(1),
                    periods=3,
                    freq="MS"
                ),
                "Predicted Revenue": np.maximum(predictions, 0)
            })

            st.dataframe(forecast)

            st.info("Forecast is an estimate, not guaranteed revenue.")

        else:
            st.info("Not enough monthly data for forecasting.")

        st.header("6. Download Cleaned Dataset")

        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            "cleaned_retail_data.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Please check that your dataset has the required columns.")

else:
    st.info("Please upload the UCI Online Retail dataset to begin.")

st.divider()
st.caption("Developed using Python, Pandas, NumPy, Scikit-learn and Streamlit")

