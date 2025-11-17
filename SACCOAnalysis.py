import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

warnings.filterwarnings("ignore")

# Set page configuration
st.set_page_config(
    page_title="SACCO Loan Default Risk Analysis - Uganda",
    page_icon="🇺🇬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2e86ab;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #2e86ab;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .risk-high {
        color: #e74c3c;
        font-weight: bold;
    }
    .risk-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .risk-low {
        color: #2ecc71;
        font-weight: bold;
    }
    .model-performance {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .uganda-flag {
        color: #FCDC04;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🇺🇬 SACCO/Microfinance Loan Default Risk Analysis - Uganda</h1>', unsafe_allow_html=True)
st.markdown("---")

def format_ugx(amount):
    """Format amount in Ugandan Shillings"""
    return f"UGX {amount:,.0f}"

def load_sample_data():
    """Load comprehensive sample data for Ugandan SACCO/microfinance scenario"""
    np.random.seed(42)
    n_samples = 1500
    
    # Create realistic Ugandan SACCO/microfinance data
    sample_data = {
        'client_id': range(1, n_samples + 1),
        'age': np.random.normal(38, 12, n_samples).astype(int),
        'gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.55, 0.45]),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], n_samples, p=[0.25, 0.6, 0.1, 0.05]),
        'dependents': np.random.poisson(2.0, n_samples),  # Higher dependents typical in Uganda
        'education': np.random.choice(['Primary', 'Secondary', 'Tertiary', 'Vocational', 'None'], n_samples, p=[0.3, 0.4, 0.15, 0.1, 0.05]),
        'employment_status': np.random.choice(['Formally Employed', 'Self-Employed', 'Casual Labor', 'Farming', 'Small Business'], n_samples, p=[0.2, 0.25, 0.15, 0.3, 0.1]),
        'employment_years': np.random.exponential(4, n_samples).astype(int),
        'monthly_income': np.random.uniform(300000, 3000000, n_samples).astype(int),  # UGX 300K to 3M
        'business_type': np.random.choice(['Agriculture', 'Retail Shop', 'Boda Boda', 'Salon', 'Restaurant', 'None'], n_samples, p=[0.35, 0.2, 0.15, 0.1, 0.1, 0.1]),
        'credit_score': np.random.normal(580, 120, n_samples).astype(int),  # Lower average credit score
        'existing_loans': np.random.poisson(0.8, n_samples),
        'existing_loan_balance': np.random.uniform(0, 5000000, n_samples).astype(int),  # UGX up to 5M
        'savings_balance': np.random.uniform(0, 2000000, n_samples).astype(int),  # UGX up to 2M
        'loan_amount': np.random.uniform(500000, 10000000, n_samples).astype(int),  # UGX 500K to 10M
        'loan_term': np.random.choice([3, 6, 12, 18, 24], n_samples, p=[0.1, 0.3, 0.4, 0.15, 0.05]),  # Shorter terms common
        'interest_rate': np.random.uniform(15, 30, n_samples),  # Higher interest rates typical
        'loan_purpose': np.random.choice(['Agriculture', 'Business Capital', 'School Fees', 'Medical', 'Home Improvement', 'Boda Boda'], n_samples, p=[0.3, 0.25, 0.15, 0.1, 0.1, 0.1]),
        'collateral_value': np.random.uniform(0, 15000000, n_samples).astype(int),  # UGX up to 15M
        'previous_defaults': np.random.poisson(0.4, n_samples),  # Slightly higher default history
        'group_member': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),  # High group membership
        'location': np.random.choice(['Kampala', 'Wakiso', 'Mbarara', 'Gulu', 'Jinja', 'Rural Village'], n_samples, p=[0.3, 0.15, 0.1, 0.1, 0.1, 0.25]),
        'mobile_money_user': np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),  # High mobile money adoption
    }
    
    # Ensure reasonable ranges for Ugandan context
    sample_data['age'] = np.clip(sample_data['age'], 18, 70)
    sample_data['credit_score'] = np.clip(sample_data['credit_score'], 300, 850)
    sample_data['employment_years'] = np.clip(sample_data['employment_years'], 0, 40)
    sample_data['previous_defaults'] = np.clip(sample_data['previous_defaults'], 0, 5)
    sample_data['existing_loans'] = np.clip(sample_data['existing_loans'], 0, 5)
    
    # Calculate derived features
    df = pd.DataFrame(sample_data)
    df['loan_to_income'] = df['loan_amount'] / (df['monthly_income'] + 1)
    df['debt_to_income'] = (df['existing_loan_balance'] + df['loan_amount']) / (df['monthly_income'] + 1)
    df['collateral_coverage'] = df['collateral_value'] / (df['loan_amount'] + 1)
    
    # Create target variable based on realistic risk factors for Uganda
    default_prob = (
        0.25 * (df['credit_score'] < 500).astype(int) +  # Lower threshold for Uganda
        0.20 * (df['loan_to_income'] > 0.6).astype(int) +  # Higher threshold
        0.15 * (df['previous_defaults'] > 0).astype(int) +
        0.10 * (df['employment_status'].isin(['Casual Labor', 'Farming'])).astype(int) +  # Higher risk employment
        0.10 * (df['debt_to_income'] > 0.7).astype(int) +  # Higher threshold
        0.08 * (df['collateral_coverage'] < 0.3).astype(int) +  # Lower collateral requirement
        0.07 * (df['location'] == 'Rural Village').astype(int) +  # Rural risk factor
        0.05 * np.random.random(n_samples)
    )
    
    df['default_probability'] = default_prob
    df['default'] = (df['default_probability'] > 0.5).astype(int)
    
    # Drop the probability column (not for real prediction)
    df = df.drop('default_probability', axis=1)
    
    return df

def ensure_consistent_data_format():
    """Ensure all categorical variables used in plots have consistent formatting"""
    if 'df_clean' in st.session_state:
        df = st.session_state.df_clean.copy()
        
        # Create consistent string mappings for plotting
        if 'default' in df.columns:
            df['default_str'] = df['default'].map({0: 'No Default', 1: 'Default'})
        
        if 'mobile_money_user' in df.columns:
            df['mobile_money_str'] = df['mobile_money_user'].map({0: 'No Mobile Money', 1: 'Uses Mobile Money'})
        
        if 'group_member' in df.columns:
            df['group_member_str'] = df['group_member'].map({0: 'Not Group Member', 1: 'Group Member'})
        
        st.session_state.df_plot = df
    else:
        st.session_state.df_plot = pd.DataFrame()

def safe_plotting():
    """Safe plotting function with error handling"""
    try:
        if 'df_clean' not in st.session_state:
            st.error("❌ Data not found. Please upload a file or use sample data.")
            return False
        
        # Ensure consistent data format for plotting
        ensure_consistent_data_format()
        return True
    except Exception as e:
        st.error(f"Error in data access: {e}")
        return False

def create_default_distribution():
    """Create default distribution pie chart"""
    fig, ax = plt.subplots(figsize=(8, 6))
    try:
        default_counts = st.session_state.df_clean['default'].value_counts()
        labels = [f'No Default ({default_counts.get(0, 0)})', 
                 f'Default ({default_counts.get(1, 0)})']
        colors = ['#2ecc71', '#e74c3c']
        ax.pie(default_counts.values, labels=labels, autopct='%1.1f%%', 
              colors=colors, startangle=90)
        ax.set_title('Loan Default Distribution')
        return fig
    except Exception as e:
        st.error(f"Error creating default distribution: {e}")
        return fig

def create_credit_score_distribution():
    """Create credit score distribution plot - FIXED VERSION"""
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        plot_data = st.session_state.df_plot
        palette_dict = {'No Default': '#2ecc71', 'Default': '#e74c3c'}
        sns.histplot(data=plot_data, x='credit_score', hue='default_str', ax=ax, kde=True, 
                    palette=palette_dict)
        ax.set_title('Credit Score Distribution by Default Status')
        ax.legend(title='Default Status')
        return fig
    except Exception as e:
        st.error(f"Error creating credit score distribution: {e}")
        return fig

def create_loan_amount_boxplot():
    """Create loan amount boxplot in UGX - FIXED VERSION"""
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        plot_data = st.session_state.df_plot.copy()
        palette_dict = {'No Default': '#2ecc71', 'Default': '#e74c3c'}
        
        # Convert to millions for better readability
        plot_data['loan_amount_millions'] = plot_data['loan_amount'] / 1000000
        
        sns.boxplot(data=plot_data, x='default_str', y='loan_amount_millions', ax=ax, 
                   palette=palette_dict)
        ax.set_title('Loan Amount by Default Status')
        ax.set_xlabel('Default Status')
        ax.set_ylabel('Loan Amount (Million UGX)')
        return fig
    except Exception as e:
        st.error(f"Error creating loan amount boxplot: {e}")
        return fig

def create_loan_to_income_boxplot():
    """Create loan-to-income ratio boxplot - FIXED VERSION"""
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        plot_data = st.session_state.df_plot
        palette_dict = {'No Default': '#2ecc71', 'Default': '#e74c3c'}
        sns.boxplot(data=plot_data, x='default_str', y='loan_to_income', ax=ax, 
                   palette=palette_dict)
        ax.set_title('Loan-to-Income Ratio by Default Status')
        ax.set_xlabel('Default Status')
        ax.set_ylabel('Loan-to-Income Ratio')
        return fig
    except Exception as e:
        st.error(f"Error creating loan-to-income boxplot: {e}")
        return fig

def create_employment_status_bar():
    """Create employment status bar chart"""
    fig, ax = plt.subplots(figsize=(12, 6))
    try:
        employment_default = st.session_state.df_clean.groupby('employment_status')['default'].mean().sort_values(ascending=False)
        colors = ['#e74c3c', '#f39c12', '#f1c40f', '#2ecc71', '#3498db'][:len(employment_default)]
        employment_default.plot(kind='bar', ax=ax, color=colors)
        ax.set_title('Default Rate by Employment Status')
        ax.set_ylabel('Default Rate')
        ax.set_xlabel('Employment Status')
        ax.tick_params(axis='x', rotation=45)
        return fig
    except Exception as e:
        st.error(f"Error creating employment status chart: {e}")
        return fig

def create_previous_defaults_bar():
    """Create previous defaults bar chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        prev_defaults_plot = st.session_state.df_clean.groupby('previous_defaults')['default'].mean()
        prev_defaults_plot.plot(kind='bar', ax=ax, color='#e74c3c')
        ax.set_title('Default Rate by Previous Defaults')
        ax.set_xlabel('Number of Previous Defaults')
        ax.set_ylabel('Default Rate')
        return fig
    except Exception as e:
        st.error(f"Error creating previous defaults chart: {e}")
        return fig

def create_correlation_heatmap():
    """Create correlation heatmap"""
    fig, ax = plt.subplots(figsize=(12, 10))
    try:
        numerical_cols = st.session_state.df_clean.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 1:
            corr_matrix = st.session_state.df_clean[numerical_cols].corr()
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, 
                       mask=mask, fmt='.2f', cbar_kws={'shrink': 0.8})
            ax.set_title('Correlation Matrix of Numerical Features')
        else:
            ax.text(0.5, 0.5, 'Not enough numerical columns\nfor correlation matrix', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Correlation Matrix (Not Available)')
        return fig
    except Exception as e:
        st.error(f"Error creating correlation heatmap: {e}")
        return fig

def create_risk_factors_analysis():
    """Create risk factors analysis visualization - FIXED VERSION"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    try:
        plot_data = st.session_state.df_plot
        
        # Define consistent palettes
        default_palette = {'No Default': '#2ecc71', 'Default': '#e74c3c'}
        mobile_palette = {'No Mobile Money': '#e74c3c', 'Uses Mobile Money': '#2ecc71'}
        
        # Debt-to-Income vs Default
        sns.boxplot(data=plot_data, x='default_str', y='debt_to_income', ax=axes[0],
                   palette=default_palette)
        axes[0].set_title('Debt-to-Income Ratio by Default Status')
        axes[0].set_xlabel('Default Status')
        axes[0].set_ylabel('Debt-to-Income Ratio')
        
        # Collateral Coverage vs Default
        sns.boxplot(data=plot_data, x='default_str', y='collateral_coverage', ax=axes[1],
                   palette=default_palette)
        axes[1].set_title('Collateral Coverage by Default Status')
        axes[1].set_xlabel('Default Status')
        axes[1].set_ylabel('Collateral Coverage Ratio')
        
        # Location impact
        location_default = plot_data.groupby('location')['default'].mean().sort_values(ascending=False)
        location_default.plot(kind='bar', ax=axes[2], color=['#e74c3c', '#f39c12', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6'])
        axes[2].set_title('Default Rate by Location')
        axes[2].set_xlabel('Location')
        axes[2].set_ylabel('Default Rate')
        axes[2].tick_params(axis='x', rotation=45)
        
        # Mobile money impact
        mobile_default = plot_data.groupby('mobile_money_str')['default'].mean()
        mobile_default.plot(kind='bar', ax=axes[3], color=[mobile_palette.get(x, '#333333') for x in mobile_default.index])
        axes[3].set_title('Default Rate by Mobile Money Usage')
        axes[3].set_xlabel('Mobile Money Usage')
        axes[3].set_ylabel('Default Rate')
        axes[3].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Error creating risk factors analysis: {e}")
        return fig

def prepare_model_data():
    """Prepare data for machine learning models"""
    df = st.session_state.df_clean.copy()
    
    # Select features for modeling
    feature_columns = [
        'age', 'dependents', 'employment_years', 'monthly_income', 
        'credit_score', 'existing_loans', 'existing_loan_balance', 
        'savings_balance', 'loan_amount', 'loan_term', 'interest_rate',
        'collateral_value', 'previous_defaults', 'group_member', 'mobile_money_user',
        'loan_to_income', 'debt_to_income', 'collateral_coverage'
    ]
    
    # Encode categorical variables
    categorical_cols = ['gender', 'marital_status', 'education', 'employment_status', 
                       'business_type', 'loan_purpose', 'location']
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
            feature_columns.append(col + '_encoded')
    
    X = df[feature_columns]
    y = df['default']
    
    return X, y, feature_columns

def train_models():
    """Train and evaluate machine learning models"""
    X, y, feature_columns = prepare_model_data()
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        results[name] = {
            'model': model,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': cm,
            'classification_report': report,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc,
            'feature_importance': model.feature_importances_ if hasattr(model, 'feature_importances_') else None
        }
    
    # Store results in session state
    st.session_state.model_results = results
    st.session_state.feature_columns = feature_columns
    st.session_state.X_test = X_test
    st.session_state.y_test = y_test
    
    return results

def plot_model_performance(results):
    """Plot model performance metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    # Plot 1: ROC Curves
    for name, result in results.items():
        axes[0].plot(result['fpr'], result['tpr'], 
                    label=f'{name} (AUC = {result["roc_auc"]:.2f})')
    
    axes[0].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Feature Importance (Random Forest)
    if 'Random Forest' in results and results['Random Forest']['feature_importance'] is not None:
        feature_imp = pd.DataFrame({
            'feature': st.session_state.feature_columns,
            'importance': results['Random Forest']['feature_importance']
        }).sort_values('importance', ascending=True).tail(10)
        
        axes[1].barh(feature_imp['feature'], feature_imp['importance'])
        axes[1].set_title('Top 10 Feature Importance (Random Forest)')
        axes[1].set_xlabel('Importance')
    
    # Plot 3: Confusion Matrix for Random Forest
    if 'Random Forest' in results:
        cm = results['Random Forest']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2])
        axes[2].set_title('Confusion Matrix - Random Forest')
        axes[2].set_xlabel('Predicted')
        axes[2].set_ylabel('Actual')
        axes[2].set_xticklabels(['No Default', 'Default'])
        axes[2].set_yticklabels(['No Default', 'Default'])
    
    # Plot 4: Model Comparison
    model_names = list(results.keys())
    accuracy_scores = [results[name]['classification_report']['accuracy'] for name in model_names]
    
    axes[3].bar(model_names, accuracy_scores, color=['#3498db', '#2ecc71'])
    axes[3].set_title('Model Accuracy Comparison')
    axes[3].set_ylabel('Accuracy')
    for i, v in enumerate(accuracy_scores):
        axes[3].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    return fig

def create_risk_assessment_tool():
    """Create an interactive risk assessment tool for Ugandan context"""
    st.markdown('<div class="section-header">🔍 Individual Loan Risk Assessment</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Applicant Age", 18, 70, 35)
        monthly_income = st.number_input("Monthly Income (UGX)", min_value=0, value=1000000, step=50000)
        credit_score = st.slider("Credit Score", 300, 850, 550)
    
    with col2:
        employment_status = st.selectbox("Employment Status", 
                                        ["Formally Employed", "Self-Employed", "Casual Labor", "Farming", "Small Business"])
        employment_years = st.slider("Years in Current Employment", 0, 40, 3)
        existing_loans = st.slider("Number of Existing Loans", 0, 5, 1)
    
    with col3:
        loan_amount = st.number_input("Loan Amount Requested (UGX)", min_value=0, value=3000000, step=100000)
        previous_defaults = st.slider("Previous Defaults", 0, 5, 0)
        collateral_value = st.number_input("Collateral Value (UGX)", min_value=0, value=4000000, step=100000)
        location = st.selectbox("Location", ["Kampala", "Wakiso", "Mbarara", "Gulu", "Jinja", "Rural Village"])
    
    # Calculate risk factors
    loan_to_income = loan_amount / (monthly_income * 12) if monthly_income > 0 else 1
    collateral_coverage = collateral_value / loan_amount if loan_amount > 0 else 0
    
    # Simple risk scoring for Ugandan context
    risk_score = 0
    risk_factors = []
    
    # Credit score assessment (adjusted for Ugandan context)
    if credit_score < 450:
        risk_score += 3
        risk_factors.append("Very low credit score")
    elif credit_score < 550:
        risk_score += 2
        risk_factors.append("Low credit score")
    elif credit_score < 650:
        risk_score += 1
        risk_factors.append("Moderate credit score")
    
    # Loan-to-income ratio
    if loan_to_income > 0.8:
        risk_score += 3
        risk_factors.append("Very high loan-to-income ratio")
    elif loan_to_income > 0.6:
        risk_score += 2
        risk_factors.append("High loan-to-income ratio")
    elif loan_to_income > 0.4:
        risk_score += 1
        risk_factors.append("Moderate loan-to-income ratio")
    
    # Previous defaults
    if previous_defaults > 0:
        risk_score += previous_defaults * 2
        risk_factors.append(f"{previous_defaults} previous default(s)")
    
    # Employment risk
    if employment_status in ["Casual Labor", "Farming"]:
        risk_score += 2
        risk_factors.append("High-risk employment sector")
    elif employment_years < 2:
        risk_score += 1
        risk_factors.append("Short employment history")
    
    # Collateral coverage
    if collateral_coverage < 0.2:
        risk_score += 2
        risk_factors.append("Very insufficient collateral")
    elif collateral_coverage < 0.5:
        risk_score += 1
        risk_factors.append("Low collateral coverage")
    
    # Location risk
    if location == "Rural Village":
        risk_score += 1
        risk_factors.append("Rural location (higher risk)")
    
    # Determine risk level
    if risk_score >= 7:
        risk_level = "High"
        risk_color = "risk-high"
        recommendation = "Consider declining or require strong collateral/guarantor"
    elif risk_score >= 4:
        risk_level = "Medium"
        risk_color = "risk-medium"
        recommendation = "Approval with conditions: reduced amount or additional collateral"
    else:
        risk_level = "Low"
        risk_color = "risk-low"
        recommendation = "Approval recommended with standard terms"
    
    # Display results
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f'<div class="metric-card"><h3>Risk Assessment</h3>'
                   f'<p>Risk Score: <span class="{risk_color}">{risk_score}/12</span></p>'
                   f'<p>Risk Level: <span class="{risk_color}">{risk_level}</span></p>'
                   f'<p>Loan-to-Income: {loan_to_income:.2f}</p>'
                   f'<p>Collateral Coverage: {collateral_coverage:.2f}</p>'
                   f'<p><strong>Recommendation:</strong> {recommendation}</p></div>', 
                   unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card"><h3>Risk Factors</h3>', unsafe_allow_html=True)
        if risk_factors:
            for factor in risk_factors:
                st.write(f"• {factor}")
        else:
            st.write("No significant risk factors identified")
        st.markdown('</div>', unsafe_allow_html=True)

def main():
    # Data loading section
    st.sidebar.header("📁 Data Configuration")
    
    data_option = st.sidebar.radio(
        "Choose data source:",
        ["Use Sample Uganda SACCO Data", "Upload CSV File"]
    )
    
    if data_option == "Upload CSV File":
        uploaded_file = st.sidebar.file_uploader("Upload your SACCO loan data CSV", type=['csv'])
        if uploaded_file is not None:
            try:
                df_uploaded = pd.read_csv(uploaded_file)
                st.session_state.df_clean = df_uploaded
                st.sidebar.success("✅ File uploaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Error reading file: {e}")
        else:
            if 'df_clean' not in st.session_state:
                st.info("📊 Please upload a CSV file or use sample data to begin analysis.")
                return
    else:
        if 'df_clean' not in st.session_state or st.sidebar.button("🔄 Refresh Sample Data"):
            st.session_state.df_clean = load_sample_data()
            st.sidebar.success("✅ Sample Uganda SACCO data loaded successfully!")
    
    if not safe_plotting():
        return
    
    # Display basic dataset info
    st.sidebar.header("Dataset Overview")
    st.sidebar.metric("Total Loan Applications", len(st.session_state.df_clean))
    
    try:
        default_rate = st.session_state.df_clean['default'].mean()
        st.sidebar.metric("Default Rate", f"{default_rate:.2%}")
        st.sidebar.metric("Total Defaults", f"{st.session_state.df_clean['default'].sum():,}")
    except:
        st.sidebar.metric("Default Rate", "N/A")
    
    # Data preview
    if st.sidebar.checkbox("Show Data Preview"):
        st.sidebar.dataframe(st.session_state.df_clean.head(10))
    
    # Introduction Section
    st.markdown('<div class="section-header">1. Introduction - Uganda SACCO Context</div>', unsafe_allow_html=True)
    st.markdown("""
    This dashboard provides comprehensive loan default risk analysis tailored for **Ugandan SACCOs and microfinance institutions**. 
    
    **Uganda-Specific Context:**
    - Average loan sizes: UGX 500,000 - 10,000,000
    - Typical monthly incomes: UGX 300,000 - 3,000,000
    - High mobile money adoption (90%+)
    - Significant agricultural and informal sector lending
    - Strong group lending traditions
    
    **Benefits for Ugandan Financial Institutions:**
    - **Minimize financial losses** through culturally-aware risk assessment
    - **Optimize lending strategies** for Ugandan market conditions
    - **Improve portfolio quality** while supporting financial inclusion
    - **Leverage mobile money data** for better risk prediction
    """)
    
    # Key metrics row - All in UGX
    st.markdown('<div class="section-header">2. Portfolio Overview (UGX)</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        try:
            avg_loan = st.session_state.df_clean['loan_amount'].mean()
            st.metric("Average Loan Amount", format_ugx(avg_loan))
        except:
            st.metric("Average Loan Amount", "N/A")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        try:
            avg_income = st.session_state.df_clean['monthly_income'].mean()
            st.metric("Average Monthly Income", format_ugx(avg_income))
        except:
            st.metric("Average Monthly Income", "N/A")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        try:
            total_portfolio = st.session_state.df_clean['loan_amount'].sum()
            st.metric("Total Portfolio Value", format_ugx(total_portfolio))
        except:
            st.metric("Total Portfolio Value", "N/A")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        try:
            st.metric("Portfolio at Risk", f"{default_rate:.2%}")
        except:
            st.metric("Portfolio at Risk", "N/A")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Create tabs for different analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Exploratory Analysis", 
        "📈 Uganda Risk Factors", 
        "🤖 Predictive Models", 
        "🔍 Risk Assessment",
        "💡 Uganda Recommendations"
    ])
    
    with tab1:
        st.markdown('<div class="section-header">3. Exploratory Data Analysis</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Default Distribution Pie Chart
            fig = create_default_distribution()
            st.pyplot(fig)
            plt.close()
        
        with col2:
            # Credit Score Distribution
            fig = create_credit_score_distribution()
            st.pyplot(fig)
            plt.close()
        
        col3, col4 = st.columns(2)
        
        with col3:
            # Loan Amount vs Default
            fig = create_loan_amount_boxplot()
            st.pyplot(fig)
            plt.close()
        
        with col4:
            # Loan-to-Income Ratio
            fig = create_loan_to_income_boxplot()
            st.pyplot(fig)
            plt.close()
        
        # Additional distribution charts
        col5, col6 = st.columns(2)
        
        with col5:
            # Employment Status Analysis
            fig = create_employment_status_bar()
            st.pyplot(fig)
            plt.close()
        
        with col6:
            # Previous Defaults
            fig = create_previous_defaults_bar()
            st.pyplot(fig)
            plt.close()
    
    with tab2:
        st.markdown('<div class="section-header">4. Uganda-Specific Risk Factors</div>', unsafe_allow_html=True)
        
        # Risk factors visualization
        fig = create_risk_factors_analysis()
        st.pyplot(fig)
        plt.close()
        
        # Correlation heatmap
        st.subheader("Feature Correlation Heatmap")
        fig = create_correlation_heatmap()
        st.pyplot(fig)
        plt.close()
        
        # Key risk insights for Uganda
        st.subheader("Uganda-Specific Risk Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **High-Risk Indicators in Uganda:**
            - Credit scores below 500
            - Loan-to-income ratios above 0.6
            - Previous default history
            - Casual labor or subsistence farming
            - Rural village locations
            - Low collateral coverage (<30%)
            - No mobile money usage
            """)
        
        with col2:
            st.markdown("""
            **Protective Factors in Uganda:**
            - Group membership (social collateral)
            - Mobile money usage (financial inclusion)
            - Urban locations (Kampala, Wakiso)
            - Formal employment
            - Higher education levels
            - Business ownership
            - Consistent savings history
            """)
    
    with tab3:
        st.markdown('<div class="section-header">5. Predictive Modeling</div>', unsafe_allow_html=True)
        
        if st.button("Train Predictive Models"):
            with st.spinner("Training models... This may take a few moments."):
                results = train_models()
            
            st.success("✅ Models trained successfully!")
            
            # Display model performance
            st.subheader("Model Performance")
            fig = plot_model_performance(results)
            st.pyplot(fig)
            plt.close()
            
            # Model comparison details
            st.subheader("Model Comparison Details")
            
            for name, result in results.items():
                st.markdown(f'<div class="model-performance"><h4>{name}</h4>', unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{result['classification_report']['accuracy']:.3f}")
                
                with col2:
                    st.metric("Precision", f"{result['classification_report']['1']['precision']:.3f}")
                
                with col3:
                    st.metric("Recall", f"{result['classification_report']['1']['recall']:.3f}")
                
                with col4:
                    st.metric("F1-Score", f"{result['classification_report']['1']['f1-score']:.3f}")
                
                st.markdown('</div>', unsafe_allow_html=True)
        
        else:
            st.info("Click the button above to train machine learning models for default prediction.")
    
    with tab4:
        create_risk_assessment_tool()
        
        # Interactive filters for data exploration
        st.markdown("---")
        st.markdown('<div class="section-header">Data Exploration Filters</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                min_credit = st.slider("Minimum Credit Score", 
                                     min_value=int(st.session_state.df_clean['credit_score'].min()),
                                     max_value=int(st.session_state.df_clean['credit_score'].max()),
                                     value=int(st.session_state.df_clean['credit_score'].min()))
            except:
                min_credit = 300
                st.info("Credit score data not available for filtering")
        
        with col2:
            try:
                max_loan = st.slider("Maximum Loan Amount (Million UGX)", 
                                   min_value=int(st.session_state.df_clean['loan_amount'].min() / 1000000),
                                   max_value=int(st.session_state.df_clean['loan_amount'].max() / 1000000),
                                   value=int(st.session_state.df_clean['loan_amount'].max() / 1000000))
            except:
                max_loan = 10
                st.info("Loan amount data not available for filtering")
        
        # Filter data based on selections
        try:
            filtered_data = st.session_state.df_clean[
                (st.session_state.df_clean['credit_score'] >= min_credit) & 
                (st.session_state.df_clean['loan_amount'] <= max_loan * 1000000)
            ]
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Filtered Records", len(filtered_data))
            with col2:
                st.metric("Filtered Default Rate", f"{filtered_data['default'].mean():.2%}")
                
            # Show some statistics for filtered data
            if len(filtered_data) > 0:
                col3, col4 = st.columns(2)
                with col3:
                    st.metric("Average Loan (Filtered)", format_ugx(filtered_data['loan_amount'].mean()))
                with col4:
                    st.metric("Average Income (Filtered)", format_ugx(filtered_data['monthly_income'].mean()))
        except:
            st.info("Unable to filter data with current selections")
    
    with tab5:
        st.markdown('<div class="section-header">6. Uganda-Specific Recommendations</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Credit Risk Mitigation Strategies for Uganda")
            st.markdown("""
            **1. Tiered Interest Rates (UGX Context)**
            - 15-20% for low-risk clients
            - 20-25% for medium-risk clients  
            - 25-30% for high-risk clients with conditions
            
            **2. Collateral Strategies**
            - Accept land titles (common in Uganda)
            - Consider motorcycle (boda boda) logbooks
            - Group guarantees for community lending
            - Mobile money transaction history as alternative collateral
            
            **3. Agricultural Loan Considerations**
            - Season-based repayment schedules
            - Crop insurance requirements
            - Weather-indexed insurance products
            """)
        
        with col2:
            st.subheader("Uganda Portfolio Management")
            st.markdown("""
            **1. Geographic Diversification**
            - Balance urban (Kampala) vs rural exposure
            - Regional diversification across Uganda
            - Monitor agricultural region weather patterns
            
            **2. Mobile Money Integration**
            - Leverage mobile money for repayments
            - Use transaction data for credit scoring
            - Implement mobile-based early warning systems
            
            **3. Client Education Programs**
            - Financial literacy in local languages
            - Agricultural best practices training
            - Business management for entrepreneurs
            """)
        
        st.subheader("Uganda Implementation Roadmap")
        st.markdown("""
        1. **Short-term (0-3 months)**
           - Implement basic Uganda-specific risk scoring
           - Train staff on local risk factors
           - Integrate mobile money payment tracking
        
        2. **Medium-term (3-12 months)**
           - Deploy predictive models with Uganda data
           - Develop agricultural loan specialized scoring
           - Partner with mobile money providers
        
        3. **Long-term (12+ months)**
           - Advanced analytics for Ugandan market
           - Automated decision systems
           - Portfolio optimization for Ugandan economy
        """)
        
        st.subheader("Regulatory Considerations in Uganda")
        st.markdown("""
        - Comply with Uganda Microfinance Deposit-Taking Institutions Act
        - Follow Bank of Uganda guidelines
        - Adhere to consumer protection regulations
        - Implement responsible lending practices
        - Maintain transparency in pricing (UGX)
        """)
    
    # Data summary in sidebar
    st.sidebar.markdown("---")
    st.sidebar.header("Data Summary")
    st.sidebar.write(f"**Shape:** {st.session_state.df_clean.shape}")
    st.sidebar.write("**Key Uganda-Specific Columns:**")
    important_cols = ['loan_amount', 'monthly_income', 'location', 'business_type', 'mobile_money_user', 'group_member']
    for col in important_cols:
        if col in st.session_state.df_clean.columns:
            st.sidebar.write(f"- {col}")

if __name__ == "__main__":
    # Suppress matplotlib warnings only
    plt.set_loglevel('WARNING')
    main()