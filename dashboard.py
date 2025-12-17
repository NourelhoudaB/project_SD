# dashboard.py
"""
Phase 6: Advanced Interactive Dashboard
Streamlit dashboard for visualizing all results
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Energy Anomaly Detection Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    h1 {
        color: #1f77b4;
    }
    h2 {
        color: #ff7f0e;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all data with caching"""
    try:
        data = {
            'processed': pd.read_csv('data/processed_data.csv', 
                                    index_col='Datetime', parse_dates=True),
            'sarima_pred': pd.read_csv('outputs/sarima_predictions.csv', 
                                       index_col='Datetime', parse_dates=True),
            'prophet_pred': pd.read_csv('outputs/prophet_predictions.csv', 
                                        index_col='ds', parse_dates=True),
            'sarima_metrics': pd.read_csv('outputs/sarima_metrics.csv'),
            'prophet_metrics': pd.read_csv('outputs/prophet_metrics.csv'),
            'lstm_metrics': pd.read_csv('outputs/lstm_metrics.csv'),
            'model_comparison': pd.read_csv('outputs/final_model_comparison.csv'),
            'anomaly_comparison': pd.read_csv('outputs/anomaly_comparison.csv')
        }
        
        # Load anomalies
        try:
            data['anomalies_sarima'] = pd.read_csv('outputs/anomalies_sarima_statistical.csv', 
                                                   index_col=0, parse_dates=True)
            data['anomalies_prophet'] = pd.read_csv('outputs/anomalies_prophet_statistical.csv', 
                                                    index_col=0, parse_dates=True)
            data['anomalies_iso'] = pd.read_csv('outputs/anomalies_isolation_forest.csv', 
                                                parse_dates=['Datetime'])
            data['anomalies_auto'] = pd.read_csv('outputs/anomalies_autoencoder.csv', 
                                                 parse_dates=['Datetime'])
        except:
            st.warning("Some anomaly files not found")
        
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def create_time_series_plot(data, title="Energy Consumption Time Series"):
    """Create interactive time series plot"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['PJME_MW'],
        mode='lines',
        name='Energy Consumption',
        line=dict(color='royalblue', width=2),
        hovertemplate='<b>Date</b>: %{x}<br><b>Energy</b>: %{y:.2f} MW<extra></extra>'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Energy Consumption (MW)",
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    return fig

def create_forecast_comparison_plot(sarima_pred, prophet_pred):
    """Create forecast comparison plot"""
    fig = go.Figure()
    
    # Actual values
    fig.add_trace(go.Scatter(
        x=sarima_pred.index,
        y=sarima_pred['actual'],
        mode='lines',
        name='Actual',
        line=dict(color='black', width=2),
        hovertemplate='<b>Actual</b>: %{y:.2f} MW<extra></extra>'
    ))
    
    # SARIMA forecast
    fig.add_trace(go.Scatter(
        x=sarima_pred.index,
        y=sarima_pred['forecast'],
        mode='lines',
        name='SARIMA',
        line=dict(color='steelblue', width=2, dash='dash'),
        hovertemplate='<b>SARIMA</b>: %{y:.2f} MW<extra></extra>'
    ))
    
    # Prophet forecast with confidence intervals
    fig.add_trace(go.Scatter(
        x=prophet_pred.index,
        y=prophet_pred['forecast'],
        mode='lines',
        name='Prophet',
        line=dict(color='coral', width=2, dash='dot'),
        hovertemplate='<b>Prophet</b>: %{y:.2f} MW<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=prophet_pred.index,
        y=prophet_pred['upper_bound'],
        mode='lines',
        name='Prophet CI Upper',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=prophet_pred.index,
        y=prophet_pred['lower_bound'],
        mode='lines',
        name='Prophet CI',
        fill='tonexty',
        fillcolor='rgba(255, 127, 14, 0.2)',
        line=dict(width=0),
        hoverinfo='skip'
    ))
    
    fig.update_layout(
        title="Forecast Comparison: SARIMA vs Prophet",
        xaxis_title="Date",
        yaxis_title="Energy Consumption (MW)",
        hovermode='x unified',
        height=500,
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_anomaly_plot(data, anomalies_dict):
    """Create anomaly detection visualization"""
    fig = go.Figure()
    
    # Original data
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['PJME_MW'],
        mode='lines',
        name='Energy Consumption',
        line=dict(color='lightblue', width=1),
        hovertemplate='<b>Energy</b>: %{y:.2f} MW<extra></extra>'
    ))
    
    colors = {'sarima': 'red', 'prophet': 'orange', 'iso': 'purple', 'auto': 'green'}
    
    # Add anomalies from different methods
    for method, color in colors.items():
        if f'anomalies_{method}' in anomalies_dict:
            anomaly_data = anomalies_dict[f'anomalies_{method}']
            
            if method in ['sarima', 'prophet']:
                # Statistical anomalies
                fig.add_trace(go.Scatter(
                    x=anomaly_data.index,
                    y=data.loc[anomaly_data.index, 'PJME_MW'],
                    mode='markers',
                    name=f'{method.upper()} Anomalies',
                    marker=dict(size=8, color=color, symbol='x'),
                    hovertemplate=f'<b>{method.upper()} Anomaly</b><br>Energy: %{{y:.2f}} MW<extra></extra>'
                ))
            else:
                # ML anomalies
                anomaly_dates = pd.to_datetime(anomaly_data['Datetime'])
                fig.add_trace(go.Scatter(
                    x=anomaly_dates,
                    y=data.loc[anomaly_dates, 'PJME_MW'],
                    mode='markers',
                    name=f'{method.upper()} Anomalies',
                    marker=dict(size=8, color=color, symbol='diamond'),
                    hovertemplate=f'<b>{method.upper()} Anomaly</b><br>Energy: %{{y:.2f}} MW<extra></extra>'
                ))
    
    fig.update_layout(
        title="Anomaly Detection - All Methods",
        xaxis_title="Date",
        yaxis_title="Energy Consumption (MW)",
        hovermode='closest',
        height=500,
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def create_metrics_comparison(model_comparison):
    """Create model performance comparison chart"""
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('MAE Comparison', 'RMSE Comparison', 'MAPE Comparison')
    )
    
    colors = ['steelblue', 'coral', 'lightgreen']
    
    for idx, metric in enumerate(['MAE', 'RMSE', 'MAPE']):
        fig.add_trace(
            go.Bar(
                x=model_comparison['Model'],
                y=model_comparison[metric],
                name=metric,
                marker_color=colors,
                text=model_comparison[metric].round(2),
                textposition='auto',
                showlegend=False
            ),
            row=1, col=idx+1
        )
    
    fig.update_layout(
        height=400,
        template='plotly_white',
        title_text="Model Performance Comparison"
    )
    
    return fig

def create_hourly_pattern(data):
    """Create hourly consumption pattern"""
    data['hour'] = data.index.hour
    hourly_avg = data.groupby('hour')['PJME_MW'].agg(['mean', 'std'])
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=hourly_avg.index,
        y=hourly_avg['mean'],
        mode='lines+markers',
        name='Average',
        line=dict(color='royalblue', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=hourly_avg.index,
        y=hourly_avg['mean'] + hourly_avg['std'],
        mode='lines',
        name='Std Dev Upper',
        line=dict(width=0),
        showlegend=False
    ))
    
    fig.add_trace(go.Scatter(
        x=hourly_avg.index,
        y=hourly_avg['mean'] - hourly_avg['std'],
        mode='lines',
        name='Std Dev',
        fill='tonexty',
        fillcolor='rgba(65, 105, 225, 0.2)',
        line=dict(width=0)
    ))
    
    fig.update_layout(
        title="Average Hourly Energy Consumption Pattern",
        xaxis_title="Hour of Day",
        yaxis_title="Energy Consumption (MW)",
        height=400,
        template='plotly_white'
    )
    
    return fig

def main():
    # Header
    st.title("⚡ Energy Anomaly Detection & Forecasting Dashboard")
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        data = load_data()
    
    if data is None:
        st.error("Failed to load data. Please ensure all pipeline phases have been executed.")
        return
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio("Select Page", 
                           ["Overview", "Time Series", "Forecasting", 
                            "Anomaly Detection", "Model Comparison"])
    
    # Date range selector
    st.sidebar.markdown("---")
    st.sidebar.subheader("Date Range")
    
    min_date = data['processed'].index.min().date()
    max_date = data['processed'].index.max().date()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(max_date - timedelta(days=60), max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Filter data
    if len(date_range) == 2:
        filtered_data = data['processed'][date_range[0]:date_range[1]]
    else:
        filtered_data = data['processed']
    
    # Page content
    if page == "Overview":
        st.header("📈 Project Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Data Points", f"{len(data['processed']):,}")
        with col2:
            st.metric("Date Range", 
                     f"{data['processed'].index.min().strftime('%Y-%m-%d')}")
        with col3:
            st.metric("Models Trained", "3")
        with col4:
            total_anomalies = data['anomaly_comparison']['Anomalies'].sum()
            st.metric("Total Anomalies", f"{total_anomalies:,}")
        
        st.markdown("---")
        
        # Key Statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Dataset Statistics")
            stats = data['processed']['PJME_MW'].describe()
            st.dataframe(stats.to_frame().T, use_container_width=True)
        
        with col2:
            st.subheader("🏆 Best Model Performance")
            best_model = data['model_comparison'].loc[
                data['model_comparison']['MAE'].idxmin()
            ]
            st.write(f"**Best Model:** {best_model['Model']}")
            st.write(f"**MAE:** {best_model['MAE']:.2f} MW")
            st.write(f"**RMSE:** {best_model['RMSE']:.2f} MW")
            st.write(f"**MAPE:** {best_model['MAPE']:.2f}%")
        
        st.markdown("---")
        
        # Hourly pattern
        st.plotly_chart(create_hourly_pattern(data['processed']), 
                       use_container_width=True)
    
    elif page == "Time Series":
        st.header("📉 Time Series Analysis")
        
        # Time series plot
        st.plotly_chart(create_time_series_plot(filtered_data), 
                       use_container_width=True)
        
        # Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(filtered_data, x='PJME_MW', 
                              nbins=50,
                              title="Energy Consumption Distribution",
                              labels={'PJME_MW': 'Energy (MW)'})
            fig.update_layout(template='plotly_white', height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(filtered_data, y='PJME_MW',
                        title="Energy Consumption Box Plot",
                        labels={'PJME_MW': 'Energy (MW)'})
            fig.update_layout(template='plotly_white', height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Forecasting":
        st.header("🔮 Forecasting Results")
        
        # Forecast comparison
        st.plotly_chart(
            create_forecast_comparison_plot(
                data['sarima_pred'], 
                data['prophet_pred']
            ),
            use_container_width=True
        )
        
        # Metrics
        st.subheader("📊 Model Metrics")
        metrics_df = data['model_comparison'].set_index('Model')
        st.dataframe(metrics_df, use_container_width=True)
        
        # Detailed view
        st.markdown("---")
        st.subheader("🔍 Detailed Forecast View")
        
        model_choice = st.selectbox("Select Model", ["SARIMA", "Prophet"])
        
        if model_choice == "SARIMA":
            pred_data = data['sarima_pred']
        else:
            pred_data = data['prophet_pred']
        
        # Sample days slider
        n_days = st.slider("Number of days to display", 1, 30, 7)
        sample_pred = pred_data.head(n_days * 24)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sample_pred.index,
            y=sample_pred['actual'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='black', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=sample_pred.index,
            y=sample_pred['forecast'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        if model_choice == "Prophet":
            fig.add_trace(go.Scatter(
                x=sample_pred.index,
                y=sample_pred['upper_bound'],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ))
            fig.add_trace(go.Scatter(
                x=sample_pred.index,
                y=sample_pred['lower_bound'],
                fill='tonexty',
                fillcolor='rgba(255, 0, 0, 0.1)',
                line=dict(width=0),
                name='Confidence Interval'
            ))
        
        fig.update_layout(
            title=f"{model_choice} - Detailed {n_days} Days Forecast",
            xaxis_title="Date",
            yaxis_title="Energy (MW)",
            template='plotly_white',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Anomaly Detection":
        st.header("🚨 Anomaly Detection")
        
        # Anomaly visualization
        st.plotly_chart(
            create_anomaly_plot(filtered_data, data),
            use_container_width=True
        )
        
        # Anomaly counts
        st.subheader("📊 Anomaly Detection Summary")
        st.dataframe(data['anomaly_comparison'], use_container_width=True)
        
        # Method comparison chart
        fig = px.bar(data['anomaly_comparison'], 
                    x='Method', 
                    y='Anomalies',
                    color='Method',
                    title="Anomalies Detected by Each Method",
                    text='Percentage')
        fig.update_traces(texttemplate='%{text}%', textposition='outside')
        fig.update_layout(template='plotly_white', height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Anomaly details
        st.markdown("---")
        st.subheader("🔍 Anomaly Details")
        
        method = st.selectbox("Select Detection Method", 
                             ["SARIMA Statistical", "Prophet Statistical", 
                              "Isolation Forest", "Autoencoder"])
        
        method_map = {
            "SARIMA Statistical": "anomalies_sarima",
            "Prophet Statistical": "anomalies_prophet",
            "Isolation Forest": "anomalies_iso",
            "Autoencoder": "anomalies_auto"
        }
        
        if method_map[method] in data:
            anomaly_data = data[method_map[method]]
            st.write(f"**Total anomalies detected:** {len(anomaly_data)}")
            st.dataframe(anomaly_data.head(20), use_container_width=True)
    
    elif page == "Model Comparison":
        st.header("⚖️ Model Comparison")
        
        # Performance comparison
        st.plotly_chart(create_metrics_comparison(data['model_comparison']), 
                       use_container_width=True)
        
        # Detailed comparison table
        st.subheader("📊 Detailed Metrics")
        comparison_df = data['model_comparison'].set_index('Model')
        st.dataframe(comparison_df.style.highlight_min(axis=0, color='lightgreen'),
                    use_container_width=True)
        
        # Model insights
        st.markdown("---")
        st.subheader("💡 Model Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**SARIMA**")
            st.write("✅ Good for capturing seasonality")
            st.write("✅ Interpretable parameters")
            st.write("⚠️ Univariate only")
        
        with col2:
            st.markdown("**Prophet**")
            st.write("✅ Handles external regressors")
            st.write("✅ Provides uncertainty intervals")
            st.write("✅ Robust to missing data")
        
        with col3:
            st.markdown("**LSTM**")
            st.write("✅ Learns complex patterns")
            st.write("✅ Multi-step forecasting")
            st.write("⚠️ Requires more data")
    
    # Footer
    st.markdown("---")
    st.markdown("**Project:** Energy Anomaly Detection & Forecasting | **Built with:** Streamlit & Python")

if __name__ == "__main__":
    main()