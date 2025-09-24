import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import plotly.graph_objects as go

# --- CRISP-DM: Business Understanding ---
st.set_page_config(layout="wide", page_title="Interactive Linear Regression")
st.title("Interactive Simple Linear Regression Explorer")
st.markdown("""
This application demonstrates a simple linear regression problem following the CRISP-DM framework.
- **Goal:** To model the relationship between a single independent variable (X) and a dependent variable (y).
- **Process:** We will generate synthetic data, fit a linear model, and evaluate its performance.
- **Interaction:** Use the sidebar to control the data generation process and see how the model adapts.
""")

# --- Sidebar for User Inputs ---
st.sidebar.header("1. Data Generation (Data Understanding)")
st.sidebar.markdown("Modify the parameters to generate new data.")

# Allow user to modify slope 'a', noise, and number of points
a_true = st.sidebar.slider("True Slope (a)", -10.0, 10.0, 2.5, 0.1)
noise_level = st.sidebar.slider("Noise Level", 0.0, 50.0, 10.0, 0.5)
n_points = st.sidebar.slider("Number of Data Points", 50, 1000, 200, 10)
b_true = 5.0 # Fixed intercept for simplicity

# --- CRISP-DM: Data Preparation ---
@st.cache_data
def generate_data(a, b, n, noise):
    """Generates synthetic data for linear regression."""
    X = np.random.rand(n, 1) * 10  # X values from 0 to 10
    noise_values = np.random.randn(n, 1) * noise
    y = a * X + b + noise_values
    df = pd.DataFrame({'X': X.flatten(), 'y': y.flatten()})
    return df, X, y

data_load_state = st.text('Generating data...')
df, X, y = generate_data(a_true, b_true, n_points, noise_level)
data_load_state.text('Data generated successfully!')

# --- CRISP-DM: Modeling ---
st.header("2. Modeling")
st.markdown("We use `scikit-learn`'s `LinearRegression` to fit a model to the data.")

# Train the model
model = LinearRegression()
model.fit(X, y)

# Get model predictions
y_pred = model.predict(X)
df['y_pred'] = y_pred

# Get model coefficients
a_pred = model.coef_[0][0]
b_pred = model.intercept_[0]

st.markdown(f"The model has been trained. The learned parameters are:")
st.latex(f"a_{{model}} = {a_pred:.2f} \quad | \quad b_{{model}} = {b_pred:.2f}")


# --- CRISP-DM: Evaluation ---
st.header("3. Evaluation")
st.markdown("We evaluate the model both visually and with standard metrics.")

# Create two columns for metrics and plot
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Model Performance Metrics")
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    st.metric(label="R-squared (R²)", value=f"{r2:.3f}")
    st.metric(label="Mean Squared Error (MSE)", value=f"{mse:.2f}")
    st.markdown(f"""
    - **True Slope (a):** `{a_true:.2f}`
    - **Predicted Slope (a):** `{a_pred:.2f}`
    - **True Intercept (b):** `{b_true:.2f}`
    - **Predicted Intercept (b):** `{b_pred:.2f}`
    """)
    st.info("Adjust the sliders in the sidebar to see how noise and data size affect the model's accuracy.")


with col2:
    st.subheader("Visual Evaluation")
    # Create the plot
    fig = px.scatter(df, x='X', y='y', title="Linear Regression Fit", labels={'X': 'Independent Variable (X)', 'y': 'Dependent Variable (y)'})

    # Add the model's fitted line
    fig.add_trace(go.Scatter(x=df['X'], y=df['y_pred'], mode='lines', name='Model Fit', line=dict(color='red', width=3)))

    # Add the "true" line
    x_range = np.linspace(0, 10, 100)
    y_true_line = a_true * x_range + b_true
    fig.add_trace(go.Scatter(x=x_range, y=y_true_line, mode='lines', name='True Line', line=dict(color='green', dash='dash', width=3)))

    fig.update_layout(legend=dict(yanchor="top", y=0.95, xanchor="left", x=0.05))
    st.plotly_chart(fig, use_container_width=True)


# --- CRISP-DM: Deployment ---
st.header("4. Deployment")
st.success("""
This Streamlit application itself represents the 'deployment' phase of the CRISP-DM cycle.
You are interacting with a live, deployed model. By changing the parameters, you are re-training, re-evaluating,
and analyzing the model in real-time.
""")

st.subheader("Data Preview")
st.dataframe(df.head())
