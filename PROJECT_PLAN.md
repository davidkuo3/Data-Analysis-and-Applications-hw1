### **Project Report: Interactive Regression Analysis Tool**

**1. Application Summary**

This report analyzes a Streamlit application designed as an interactive demonstrator for simple linear regression. The application allows users to explore the relationship between a single independent variable (X) and a dependent variable (y) by generating synthetic data and visualizing the results of a machine learning model. The entire process is framed within the Cross-Industry Standard Process for Data Mining (CRISP-DM) methodology.

**2. Technology Stack**

*   **Language:** Python
*   **Framework:** Streamlit
*   **Libraries:** pandas, numpy, scikit-learn, plotly

**3. Core Functionality Analysis**

The application is a functional proof-of-concept that successfully implements the following features:

*   **Interactive UI:** A web-based interface built with Streamlit, featuring sidebar widgets for user input.
*   **Synthetic Data Generation:** Users can dynamically generate a dataset by controlling key parameters:
    *   True Slope (`a`) of the data-generating line.
    *   Amount of random noise.
    *   Total number of data points.
*   **Machine Learning Model:** It utilizes the `LinearRegression` model from the `scikit-learn` library to fit a line to the generated data points.
*   **Model Evaluation:** The performance of the trained model is assessed and displayed using two standard metrics:
    *   R-squared (R²)
    *   Mean Squared Error (MSE)
*   **Interactive Visualization:** A Plotly chart provides a visual representation of:
    *   The raw data points (scatter plot).
    *   The "true" line used to generate the data (dashed green line).
    *   The regression line fitted by the model (solid red line).
*   **CRISP-DM Framework:** The application's layout and headers are structured to correspond to the main phases of the CRISP-DM cycle (Business Understanding, Data Preparation, Modeling, Evaluation, and Deployment).