# ===============================================
# STREAMLIT DASHBOARD FOR BROOKLYN CRASH PREDICTIONS
# ===============================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap
import folium
from streamlit_folium import st_folium

# ===============================================
# STEP 1 — LOAD DATA AND MODEL
# ===============================================
@st.cache_data
def load_data():
    daily_df = pd.read_csv('data/daily_df.csv', parse_dates=['CRASH DATE'])
    hospitals = pd.read_csv('data/brooklyn_hospitals.csv')  # columns: name, lat, lon
    return daily_df, hospitals

@st.cache_resource
def load_model():
    model = joblib.load('models/svr_brooklyn.pkl')
    return model

daily_df, hospitals = load_data()
best_model = load_model()

# Features used in training
X_cols = [c for c in daily_df.columns if c not in ['CRASH DATE', 'DAILY_INJURIES']]

# ===============================================
# STEP 2 — SIDEBAR FOR USER INPUT
# ===============================================
st.sidebar.title("Brooklyn Crash Dashboard")
st.sidebar.markdown("### Select Date for Prediction (Future only)")

# Define min future date
last_date = daily_df['CRASH DATE'].max()
future_date = st.sidebar.date_input(
    "Prediction Date",
    value=last_date + pd.Timedelta(days=1),
    min_value=last_date + pd.Timedelta(days=1)
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Map Options")
show_hospitals = st.sidebar.checkbox("Show Hospitals on Map", value=True)

# ===============================================
# STEP 3 — FUTURE PREDICTIONS
# ===============================================
def generate_future_features(daily_df, future_date, n_days=30):
    """
    Generate lag & rolling features for future predictions
    """
    df_future = daily_df.copy()
    future_dates = pd.date_range(df_future['CRASH DATE'].max() + pd.Timedelta(days=1),
                                 future_date)
    
    for d in future_dates:
        last_row = df_future.iloc[-1].copy()
        new_row = pd.DataFrame(last_row).T
        new_row['CRASH DATE'] = d
        # Update lags and rolling
        new_row['lag_1'] = df_future['DAILY_INJURIES'].iloc[-1]
        new_row['lag_2'] = df_future['DAILY_INJURIES'].iloc[-2] if len(df_future) > 1 else new_row['lag_1']
        new_row['lag_3'] = df_future['DAILY_INJURIES'].iloc[-3] if len(df_future) > 2 else new_row['lag_1']
        new_row['lag_7'] = df_future['DAILY_INJURIES'].iloc[-7] if len(df_future) > 6 else new_row['lag_1']
        new_row['lag_14'] = df_future['DAILY_INJURIES'].iloc[-14] if len(df_future) > 13 else new_row['lag_1']
        new_row['roll_mean_7'] = df_future['DAILY_INJURIES'].iloc[-7:].mean()
        new_row['roll_mean_14'] = df_future['DAILY_INJURIES'].iloc[-14:].mean() if len(df_future) > 13 else new_row['roll_mean_7']
        # Append placeholder target
        new_row['DAILY_INJURIES'] = np.nan
        df_future = pd.concat([df_future, new_row], ignore_index=True)
    return df_future

daily_df_future = generate_future_features(daily_df, future_date)

# Predict
X_future = daily_df_future.loc[daily_df_future['CRASH DATE'] > last_date, X_cols]
y_pred_future = best_model.predict(X_future)
y_pred_future_rounded = np.ceil(y_pred_future).astype(int)
daily_df_future.loc[daily_df_future['CRASH DATE'] > last_date, 'DAILY_INJURIES_PRED'] = y_pred_future_rounded

# ===============================================
# STEP 4 — TIME SERIES VISUALIZATION
# ===============================================
st.header("Daily Injuries: Historical & Predictions")

fig = go.Figure()

# Historical
fig.add_trace(go.Scatter(
    x=daily_df['CRASH DATE'],
    y=daily_df['DAILY_INJURIES'],
    mode='lines+markers',
    name='Actual Injuries',
    line=dict(color='blue')
))

# Predicted
future_plot = daily_df_future.loc[daily_df_future['CRASH DATE'] > last_date]
fig.add_trace(go.Scatter(
    x=future_plot['CRASH DATE'],
    y=future_plot['DAILY_INJURIES_PRED'],
    mode='lines+markers',
    name='Predicted Injuries',
    line=dict(color='red', dash='dot')
))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Number of Injuries",
    hovermode='x unified'
)
st.plotly_chart(fig, use_container_width=True)

# Show prediction for selected future date
selected_pred = daily_df_future.loc[daily_df_future['CRASH DATE'] == pd.Timestamp(future_date), 'DAILY_INJURIES_PRED'].values[0]
st.subheader(f"Predicted Injuries on {future_date}: {selected_pred}")

# ===============================================
# STEP 5 — MODEL METRICS
# ===============================================
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.header("Model Performance (Test Set)")

y_test = daily_df.loc[daily_df.index >= int(len(daily_df)*0.8), 'DAILY_INJURIES']
X_test = daily_df.loc[daily_df.index >= int(len(daily_df)*0.8), X_cols]
y_test_pred = best_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae = mean_absolute_error(y_test, y_test_pred)
mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
r2 = r2_score(y_test, y_test_pred)

st.metric("RMSE", f"{rmse:.2f}")
st.metric("MAE", f"{mae:.2f}")
st.metric("MAPE (%)", f"{mape:.2f}%")
st.metric("R²", f"{r2:.2f}")

# ===============================================
# STEP 6 — FEATURE IMPORTANCE USING SHAP
# ===============================================
st.header("Feature Importance (SHAP)")

explainer = shap.Explainer(best_model.named_steps['svr'], daily_df[X_cols])
shap_values = explainer(daily_df[X_cols])

shap.summary_plot(shap_values, daily_df[X_cols], show=False)
st.pyplot(bbox_inches='tight')

# ===============================================
# STEP 7 — CORRELATION HEATMAP
# ===============================================
st.header("Feature Correlation Heatmap")
corr = daily_df[X_cols].corr()
fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', aspect="auto")
st.plotly_chart(fig_corr, use_container_width=True)

# ===============================================
# STEP 8 — BROOKLYN MAP WITH HOSPITALS
# ===============================================
st.header("Brooklyn Hospitals Map")

m = folium.Map(location=[40.6782, -73.9442], zoom_start=12)  # Brooklyn center

# Highlight Brooklyn polygon (optional if you have shapefile)
# folium.GeoJson(brooklyn_geojson).add_to(m)

# Hospitals
if show_hospitals:
    for _, row in hospitals.iterrows():
        folium.Marker(
            location=[row['lat'], row['lon']],
            popup=row['name'],
            icon=folium.Icon(color='red', icon='plus-sign')
        ).add_to(m)

st_folium(m, width=700, height=500)