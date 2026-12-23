import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils import resample
import warnings
import io

# Configure the page
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Suppress warnings
warnings.filterwarnings('ignore')

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #28969e;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-text {
        color: #28a745;
        font-weight: bold;
    }
    .warning-text {
        color: #ffc107;
        font-weight: bold;
    }
    .info-text {
        color: #17a2b8;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🎓 Student Performance Predictor</h1>', unsafe_allow_html=True)
st.markdown("""
This application analyzes student performance data and builds predictive models to forecast final exam scores 
based on assignments, quizzes, midterms, and project performance.
""")

# Data loading functions
@st.cache_data
def load_and_clean_data(uploaded_file):
    """Load and clean data from uploaded Excel file"""
    try:
        data_frames = []
        all_sheets = pd.read_excel(uploaded_file, sheet_name=None, header=0)
        
        for name, df in all_sheets.items():
            df_clean = df[pd.to_numeric(df.iloc[:, 0], errors='coerce').notnull()].copy()
            data_frames.append(df_clean)

        full_data = pd.concat(data_frames, ignore_index=True)
        full_data = full_data.fillna(0)
        
        # Rename columns
        rename_map = {
            'S-I': 'Midterm1',
            'S-II': 'Midterm2',
            'Final': 'FinalExam'
        }
        full_data.rename(columns=rename_map, inplace=True)
        
        # Remove leakage columns
        leakage_cols = [c for c in full_data.columns if ':' in c and 
                       ('Midterm' in c or 'S-I' in c or 'S-II' in c or 'Final' in c or 'Proj' in c)]
        
        clean_data = full_data.drop(columns=leakage_cols)
        clean_data = clean_data.apply(pd.to_numeric, errors='coerce').fillna(0)
        
        return clean_data, None
        
    except Exception as e:
        return None, f"Error loading data: {str(e)}"

@st.cache_data
def create_sample_data():
    """Create sample student performance data"""
    np.random.seed(42)
    n_students = 254
    
    # Create sample data
    data = {
        'Unnamed: 0': range(1, n_students + 1),
        'As:1': np.random.uniform(0, 120, n_students),
        'As:2': np.random.uniform(0, 100, n_students),
        'As:3': np.random.uniform(0, 100, n_students),
        'As:4': np.random.uniform(0, 80, n_students),
        'As:5': np.random.uniform(0, 120, n_students),
        'As:6': np.random.uniform(0, 100, n_students),
        'Qz:1': np.random.uniform(0, 12, n_students),
        'Qz:2': np.random.uniform(0, 12, n_students),
        'Qz:3': np.random.uniform(0, 12, n_students),
        'Qz:4': np.random.uniform(0, 12, n_students),
        'Qz:5': np.random.uniform(0, 12, n_students),
        'Qz:6': np.random.uniform(0, 12, n_students),
        'Qz:7': np.random.uniform(0, 12, n_students),
        'Qz:8': np.random.uniform(0, 12, n_students),
        'Midterm1': np.random.uniform(0, 15, n_students),
        'Midterm2': np.random.uniform(0, 15, n_students),
        'FinalExam': np.random.uniform(0, 40, n_students),
        'Proj': np.random.uniform(0, 20, n_students)
    }
    
    # Add correlations to make data realistic
    df = pd.DataFrame(data)
    
    # Final exam correlated with assignments and midterms
    df['FinalExam'] = (df['As:1'] * 0.1 + df['As:2'] * 0.1 + df['As:3'] * 0.1 + 
                       df['Midterm1'] * 1.2 + df['Midterm2'] * 1.2 + 
                       np.random.normal(0, 5, n_students))
    df['FinalExam'] = np.clip(df['FinalExam'], 0, 40)
    
    return df

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose a section", 
    ["🏠 Home", "📊 Data Overview", "📈 EDA", "🤖 Model Training", "🔮 Predictions", "📥 Download Results"])

# Home Section
if app_mode == "🏠 Home":
    st.markdown('<h2 class="section-header">Welcome to the Student Performance Predictor</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📚 Data Analysis</h3>
            <p>Explore student performance data with interactive visualizations and statistical insights.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 ML Models</h3>
            <p>Build and compare multiple machine learning models to predict final exam scores.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🔮 Predictions</h3>
            <p>Make individual predictions and analyze feature importance for student performance.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Data source selection
    st.markdown('<h3 class="section-header">Select Data Source</h3>', unsafe_allow_html=True)
    
    data_source = st.radio("Choose your data source:", 
                          ["📁 Upload your own Excel file", "🎯 Use sample data for demonstration"])
    
    if data_source == "📁 Upload your own Excel file":
        uploaded_file = st.file_uploader("Choose an Excel file with student performance data", type="xlsx")
        
        if uploaded_file is not None:
            with st.spinner('⏳ Loading and cleaning data...'):
                df, error = load_and_clean_data(uploaded_file)
                
            if error:
                st.error(f"❌ {error}")
            else:
                st.session_state.df = df
                st.success(f"✅ Data loaded successfully!")
                st.info(f"📊 Dataset shape: {df.shape}")
                
    else:  # Use sample data
        if st.button("🔄 Generate Sample Data"):
            with st.spinner('Creating sample student performance data...'):
                df = create_sample_data()
                st.session_state.df = df
                st.success(f"✅ Sample data generated successfully!")
                st.info(f"📊 Dataset shape: {df.shape}")
                
                # Show sample data info
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Students", len(df))
                with col2:
                    st.metric("Features", len(df.columns))
                with col3:
                    st.metric("Data Type", "Sample Data")
                
                # Show preview
                st.subheader("Sample Data Preview")
                st.dataframe(df.head(10), use_container_width=True)

# Data Overview Section
elif app_mode == "📊 Data Overview":
    st.markdown('<h2 class="section-header">Data Overview</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please load data first in the Home section.")
        st.stop()
    
    df = st.session_state.df
    
    # Dataset information
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Dataset Info")
        buffer = io.StringIO()
        df.info(buf=buffer)
        st.text(buffer.getvalue())
    
    # Statistical summary
    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)
    
    # Column information
    st.subheader("Column Information")
    col_info = pd.DataFrame({
        'Column Name': df.columns,
        'Data Type': df.dtypes,
        'Non-Null Count': df.count(),
        'Null Count': df.isnull().sum()
    })
    st.dataframe(col_info, use_container_width=True)

# EDA Section
elif app_mode == "📈 EDA":
    st.markdown('<h2 class="section-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please load data first in the Home section.")
        st.stop()
    
    df = st.session_state.df
    
    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    
    # Select only numeric columns for correlation
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax,
                square=True, fmt='.2f', linewidths=0.5)
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    st.pyplot(fig)
    
    # Feature distributions
    st.subheader("Feature Distributions")
    
    feature_to_plot = st.selectbox("Select feature to visualize:", numeric_cols)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        df[feature_to_plot].hist(bins=30, ax=ax, alpha=0.7, color='skyblue', edgecolor='black')
        ax.set_title(f'Distribution of {feature_to_plot}', fontsize=14, fontweight='bold')
        ax.set_xlabel(feature_to_plot)
        ax.set_ylabel('Frequency')
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(y=df[feature_to_plot], ax=ax, color='lightcoral')
        ax.set_title(f'Box Plot of {feature_to_plot}', fontsize=14, fontweight='bold')
        ax.set_ylabel(feature_to_plot)
        st.pyplot(fig)
    
    # Performance vs Final Exam scatter plots
    st.subheader("Relationship with Final Exam")
    
    if 'FinalExam' in df.columns:
        feature_for_scatter = st.selectbox("Select feature to compare with Final Exam:", 
                                          [col for col in numeric_cols if col != 'FinalExam' and col != 'Unnamed: 0'])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df, x=feature_for_scatter, y='FinalExam', alpha=0.6, ax=ax)
        ax.set_title(f'{feature_for_scatter} vs Final Exam', fontsize=14, fontweight='bold')
        ax.set_xlabel(feature_for_scatter)
        ax.set_ylabel('Final Exam Score')
        
        # Add trend line
        z = np.polyfit(df[feature_for_scatter], df['FinalExam'], 1)
        p = np.poly1d(z)
        plt.plot(df[feature_for_scatter], p(df[feature_for_scatter]), "r--", alpha=0.8)
        
        st.pyplot(fig)
    else:
        st.warning("FinalExam column not found in the dataset.")

# Model Training Section
elif app_mode == "🤖 Model Training":
    st.markdown('<h2 class="section-header">Machine Learning Model Training</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please load data first in the Home section.")
        st.stop()
    
    df = st.session_state.df
    
    # Model configuration
    st.subheader("Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Auto-detect target column
        possible_targets = ['FinalExam', 'Midterm1', 'Midterm2']
        available_targets = [col for col in possible_targets if col in df.columns]
        if available_targets:
            target_feature = st.selectbox("Select target feature:", available_targets)
        else:
            target_feature = st.selectbox("Select target feature:", 
                                         [col for col in df.columns if col != 'Unnamed: 0'])
    
    with col2:
        test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
        random_state = st.number_input("Random state", value=42, min_value=0, max_value=100)
    
    # Feature selection
    available_features = [col for col in df.columns if col != target_feature and col != 'Unnamed: 0']
    selected_features = st.multiselect("Select features for modeling:", 
                                      available_features, 
                                      default=available_features[:min(5, len(available_features))])
    
    if not selected_features:
        st.warning("⚠️ Please select at least one feature for modeling.")
        st.stop()
    
    # Prepare data
    X = df[selected_features]
    y = df[target_feature]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Model selection and training
    st.subheader("Model Training & Evaluation")
    
    model_type = st.selectbox("Select model type:", 
                             ["Linear Regression", "Polynomial Regression (Degree 2)"])
    
    if st.button("🚀 Train Model"):
        with st.spinner('Training model...'):
            
            if model_type == "Linear Regression":
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
            elif model_type == "Polynomial Regression (Degree 2)":
                poly_model = Pipeline([
                    ('poly', PolynomialFeatures(degree=2)),
                    ('linear', LinearRegression())
                ])
                poly_model.fit(X_train, y_train)
                y_pred = poly_model.predict(X_test)
                model = poly_model
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            # Store model in session state
            st.session_state.model = model
            st.session_state.model_type = model_type
            st.session_state.features = selected_features
            st.session_state.target = target_feature
            st.session_state.metrics = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R²': r2
            }
            
            st.success("✅ Model trained successfully!")
            
            # Display metrics
            st.subheader("Model Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("MAE", f"{mae:.4f}")
            with col2:
                st.metric("MSE", f"{mse:.4f}")
            with col3:
                st.metric("RMSE", f"{rmse:.4f}")
            with col4:
                st.metric("R² Score", f"{r2:.4f}")
            
            # Actual vs Predicted plot
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(y_test, y_pred, alpha=0.6, color='blue')
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            ax.set_xlabel('Actual Values')
            ax.set_ylabel('Predicted Values')
            ax.set_title('Actual vs Predicted Values', fontsize=14, fontweight='bold')
            st.pyplot(fig)
            
            # Residual plot
            fig, ax = plt.subplots(figsize=(10, 6))
            residuals = y_test - y_pred
            ax.scatter(y_pred, residuals, alpha=0.6, color='green')
            ax.axhline(y=0, color='red', linestyle='--')
            ax.set_xlabel('Predicted Values')
            ax.set_ylabel('Residuals')
            ax.set_title('Residual Plot', fontsize=14, fontweight='bold')
            st.pyplot(fig)

# Predictions Section
elif app_mode == "🔮 Predictions":
    st.markdown('<h2 class="section-header">Make Predictions</h2>', unsafe_allow_html=True)
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train a model first in the Model Training section.")
        st.stop()
    
    model = st.session_state.model
    model_type = st.session_state.model_type
    features = st.session_state.features
    target = st.session_state.target
    
    st.info(f"Using {model_type} to predict {target} with features: {', '.join(features)}")
    
    st.subheader("Input Features for Prediction")
    
    # Create input fields for each feature
    input_data = {}
    cols = st.columns(2)
    
    for i, feature in enumerate(features):
        with cols[i % 2]:
            if feature in st.session_state.df.columns:
                min_val = float(st.session_state.df[feature].min())
                max_val = float(st.session_state.df[feature].max())
                mean_val = float(st.session_state.df[feature].mean())
                
                input_data[feature] = st.number_input(
                    f"{feature}",
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    step=0.1,
                    help=f"Range: {min_val:.2f} to {max_val:.2f}, Mean: {mean_val:.2f}"
                )
    
    if st.button("🎯 Predict"):
        # Prepare input for prediction
        input_df = pd.DataFrame([input_data])
        
        # Make prediction
        try:
            prediction = model.predict(input_df)[0]
            
            # Display prediction
            st.subheader("Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Predicted {target}</h3>
                    <h2 class="success-text">{prediction:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Provide context
                if target in st.session_state.df.columns:
                    actual_mean = st.session_state.df[target].mean()
                    actual_std = st.session_state.df[target].std()
                    
                    if prediction > actual_mean + actual_std:
                        performance = "Excellent"
                        color_class = "success-text"
                    elif prediction > actual_mean:
                        performance = "Above Average"
                        color_class = "info-text"
                    else:
                        performance = "Below Average"
                        color_class = "warning-text"
                    
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>Performance Level</h3>
                        <h2 class="{color_class}">{performance}</h2>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Show input summary
            st.subheader("Input Summary")
            input_summary = pd.DataFrame({
                'Feature': features,
                'Input Value': [input_data[feat] for feat in features]
            })
            st.dataframe(input_summary, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")

# Download Results Section
elif app_mode == "📥 Download Results":
    st.markdown('<h2 class="section-header">Download Results</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please load data first in the Home section.")
        st.stop()
    
    df = st.session_state.df
    
    # Download options
    st.subheader("Download Processed Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Download as CSV
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name="student_performance_processed.csv",
            mime="text/csv",
            help="Download the cleaned and processed dataset as CSV"
        )
    
    with col2:
        # Download as Excel
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=False, sheet_name='Processed_Data')
        output.seek(0)
        
        st.download_button(
            label="📥 Download as Excel",
            data=output,
            file_name="student_performance_processed.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="Download the cleaned and processed dataset as Excel"
        )
    
    # Model results download
    if 'model' in st.session_state:
        st.subheader("Download Model Information")
        
        model_info = {
            'Model Type': st.session_state.model_type,
            'Target Feature': st.session_state.target,
            'Features Used': ', '.join(st.session_state.features),
            'Performance Metrics': st.session_state.metrics
        }
        
        model_info_text = f"""
        MODEL INFORMATION
        =================
        
        Model Type: {model_info['Model Type']}
        Target Feature: {model_info['Target Feature']}
        Features Used: {model_info['Features Used']}
        
        Performance Metrics:
        - MAE: {model_info['Performance Metrics']['MAE']:.4f}
        - MSE: {model_info['Performance Metrics']['MSE']:.4f}
        - RMSE: {model_info['Performance Metrics']['RMSE']:.4f}
        - R²: {model_info['Performance Metrics']['R²']:.4f}
        
        Generated by Student Performance Predictor
        """
        
        st.download_button(
            label="📄 Download Model Report",
            data=model_info_text,
            file_name="model_performance_report.txt",
            mime="text/plain",
            help="Download model configuration and performance metrics"
        )

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "🎓 Student Performance Predictor | Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)