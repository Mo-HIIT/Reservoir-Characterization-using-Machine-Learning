"""
Utility functions for Reservoir Characterization ML Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import joblib
import pickle

# Facies configuration
FACIES_COLORS = ['#F4D03F', '#F5B041', '#DC7633', '#6E2C00', 
                 '#1B4F72', '#2E86C1', '#AED6F1', '#A569BD', '#196F3D']

FACIES_LABELS = ['SS', 'CSiS', 'FSiS', 'SiSh', 'MS', 'WS', 'D', 'PS', 'BS']

FACIES_FULL_NAMES = ['Sandstone', 'Coarse Siltstone', 'Fine Siltstone', 
                    'Silt Shale', 'Mudstone', 'Wackestone', 'Dolomite', 
                    'Packstone', 'Bafflestone']

FACIES_COLOR_MAP = dict(zip(FACIES_LABELS, FACIES_COLORS))
FACIES_NAME_MAP = dict(zip(FACIES_LABELS, FACIES_FULL_NAMES))

def load_data(file_path='training_data.csv'):
    """
    Load and preprocess the reservoir characterization dataset
    
    Parameters:
    file_path: str, path to the CSV file
    
    Returns:
    DataFrame: loaded and cleaned data
    """
    try:
        data = pd.read_csv(file_path)
        print(f"Dataset loaded successfully: {data.shape}")
        return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

def add_facies_labels(data):
    """
    Add facies label columns to the dataset
    
    Parameters:
    data: DataFrame, the dataset
    
    Returns:
    DataFrame: dataset with added facies labels
    """
    def label_facies(row, labels):
        return labels[row['Facies'] - 1]
    
    data = data.copy()
    data['FaciesLabel'] = data.apply(lambda row: label_facies(row, FACIES_LABELS), axis=1)
    data['FaciesName'] = data['FaciesLabel'].map(FACIES_NAME_MAP)
    return data

def create_well_log_plot(well_data, title_suffix=""):
    """
    Create a comprehensive well log plot
    
    Parameters:
    well_data: DataFrame, data for a single well
    title_suffix: str, additional title text
    
    Returns:
    matplotlib Figure
    """
    well_data = well_data.sort_values(by='Depth')
    cmap_facies = plt.matplotlib.colors.ListedColormap(FACIES_COLORS, 'indexed')
    
    ztop = well_data.Depth.min()
    zbot = well_data.Depth.max()
    
    cluster = np.repeat(np.expand_dims(well_data['Facies'].values, 1), 100, 1)
    
    fig, ax = plt.subplots(nrows=1, ncols=7, figsize=(15, 12))
    
    # Plot logs
    ax[0].plot(well_data.GR, well_data.Depth, '-g', linewidth=1.5)
    ax[1].plot(well_data.ILD_log10, well_data.Depth, '-b', linewidth=1.5)
    ax[2].plot(well_data.DeltaPHI, well_data.Depth, '-', color='0.5', linewidth=1.5)
    ax[3].plot(well_data.PHIND, well_data.Depth, '-r', linewidth=1.5)
    ax[4].plot(well_data.PE, well_data.Depth, '-k', linewidth=1.5)
    ax[5].plot(well_data.NM_M, well_data.Depth, '-m', linewidth=1.5)
    
    # Plot facies
    im = ax[6].imshow(cluster, interpolation='none', aspect='auto',
                    cmap=cmap_facies, vmin=1, vmax=9)
    
    # Add colorbar
    divider = plt.matplotlib.axes_grid1.make_axes_locatable(ax[6])
    cax = divider.append_axes("right", size="20%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label((17*' ').join([' SS ', 'CSiS', 'FSiS', 'SiSh', 
                                  ' MS ', ' WS ', ' D  ', ' PS ', ' BS ']))
    cbar.set_ticks(range(0, 1))
    cbar.set_ticklabels('')
    
    # Configure axes
    for i in range(len(ax)-1):
        ax[i].set_ylim(ztop, zbot)
        ax[i].invert_yaxis()
        ax[i].grid(alpha=0.3)
        ax[i].locator_params(axis='x', nbins=3)
    
    # Set labels
    ax[0].set_xlabel("GR")
    ax[0].set_xlim(well_data.GR.min(), well_data.GR.max())
    ax[1].set_xlabel("ILD_log10")
    ax[1].set_xlim(well_data.ILD_log10.min(), well_data.ILD_log10.max())
    ax[2].set_xlabel("DeltaPHI")
    ax[2].set_xlim(well_data.DeltaPHI.min(), well_data.DeltaPHI.max())
    ax[3].set_xlabel("PHIND")
    ax[3].set_xlim(well_data.PHIND.min(), well_data.PHIND.max())
    ax[4].set_xlabel("PE")
    ax[4].set_xlim(well_data.PE.min(), well_data.PE.max())
    ax[5].set_xlabel("NM_M")
    ax[5].set_xlim(well_data.NM_M.min(), well_data.NM_M.max())
    ax[6].set_xlabel('Facies')
    
    # Remove y-tick labels for all but first plot
    for i in range(1, len(ax)):
        ax[i].set_yticklabels([])
    
    ax[6].set_xticklabels([])
    
    fig.suptitle(f'Well: {well_data.iloc[0]["Well Name"]} {title_suffix}', 
                 fontsize=14, fontweight='bold', y=0.94)
    
    plt.tight_layout()
    return fig

def predict_facies(new_data, model_path='reservoir_facies_classifier.joblib', 
                  scaler_path='feature_scaler.joblib', metadata_path='model_metadata.pkl'):
    """
    Predict facies for new well log data
    
    Parameters:
    new_data: DataFrame, new well log measurements
    model_path: str, path to saved model
    scaler_path: str, path to saved scaler
    metadata_path: str, path to metadata file
    
    Returns:
    DataFrame: predictions with confidence scores
    """
    # Load model and artifacts
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    # Prepare data
    X_new = new_data[metadata['feature_columns']]
    X_new_scaled = scaler.transform(X_new)
    
    # Make predictions
    predictions = model.predict(X_new_scaled)
    prediction_proba = model.predict_proba(X_new_scaled)
    
    # Create results dataframe
    results = new_data.copy()
    results['Predicted_Facies'] = predictions
    results['Predicted_Label'] = results['Predicted_Facies'].map(
        lambda x: metadata['facies_labels'][x-1]
    )
    results['Predicted_Name'] = results['Predicted_Label'].map(
        dict(zip(metadata['facies_labels'], metadata['facies_full_names']))
    )
    
    # Add confidence scores
    results['Confidence'] = np.max(prediction_proba, axis=1)
    
    return results

def create_correlation_heatmap(data, features=None):
    """
    Create a correlation heatmap for the specified features
    
    Parameters:
    data: DataFrame, the dataset
    features: list, features to include in correlation
    
    Returns:
    matplotlib Figure
    """
    if features is None:
        features = ['GR', 'ILD_log10', 'DeltaPHI', 'PHIND', 'PE', 'NM_M', 'RELPOS']
    
    correlation_matrix = data[features].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', cbar_kws={'label': 'Correlation Coefficient'})
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    return fig

def evaluate_model_performance(y_true, y_pred, facies_labels=None):
    """
    Evaluate model performance with detailed metrics
    
    Parameters:
    y_true: array, true labels
    y_pred: array, predicted labels
    facies_labels: list, facies label names
    
    Returns:
    dict: performance metrics
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    if facies_labels is None:
        facies_labels = FACIES_LABELS
    
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=facies_labels, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm
    }

def plot_feature_importance(model, feature_names, title="Feature Importance"):
    """
    Plot feature importance for tree-based models
    
    Parameters:
    model: trained model with feature_importances_ attribute
    feature_names: list, feature names
    title: str, plot title
    
    Returns:
    matplotlib Figure
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not have feature_importances_ attribute")
        return None
    
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=feature_importance_df, x='Importance', y='Feature', palette='rocket')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    return fig

def create_facies_distribution_plot(data):
    """
    Create facies distribution plots
    
    Parameters:
    data: DataFrame with facies information
    
    Returns:
    matplotlib Figure
    """
    facies_counts = data['FaciesLabel'].value_counts().reindex(FACIES_LABELS)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot
    facies_counts.plot(kind='bar', color=FACIES_COLORS, ax=ax1)
    ax1.set_title('Distribution of Data by Facies', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Facies Type', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3)
    
    # Pie chart
    ax2.pie(facies_counts.values, labels=facies_counts.index, colors=FACIES_COLORS, 
            autopct='%1.1f%%', startangle=90)
    ax2.set_title('Facies Distribution Percentage', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig

def save_model_artifacts(model, scaler, metadata, model_dir="."):
    """
    Save model artifacts for deployment
    
    Parameters:
    model: trained model
    scaler: fitted scaler
    metadata: dict, model metadata
    model_dir: str, directory to save artifacts
    """
    import os
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(model_dir, 'reservoir_facies_classifier.joblib')
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = os.path.join(model_dir, 'feature_scaler.joblib')
    joblib.dump(scaler, scaler_path)
    
    # Save metadata
    metadata_path = os.path.join(model_dir, 'model_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Model artifacts saved to {model_dir}:")
    print(f"- Model: {model_path}")
    print(f"- Scaler: {scaler_path}")
    print(f"- Metadata: {metadata_path}")

def load_model_artifacts(model_dir="."):
    """
    Load model artifacts for prediction
    
    Parameters:
    model_dir: str, directory containing artifacts
    
    Returns:
    tuple: (model, scaler, metadata)
    """
    import os
    
    model_path = os.path.join(model_dir, 'reservoir_facies_classifier.joblib')
    scaler_path = os.path.join(model_dir, 'feature_scaler.joblib')
    metadata_path = os.path.join(model_dir, 'model_metadata.pkl')
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    return model, scaler, metadata
