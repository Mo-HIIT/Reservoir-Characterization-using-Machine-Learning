"""
Demo script for Reservoir Characterization ML Project
This script demonstrates how to use the trained model for predictions.
"""

import pandas as pd
import numpy as np
from utilities import predict_facies, load_model_artifacts, create_well_log_plot

def create_sample_data():
    """
    Create sample well log data for demonstration
    
    Returns:
    DataFrame: sample well log data
    """
    # Generate realistic-looking well log data
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'Depth': np.linspace(2500, 3000, n_samples),
        'GR': np.random.normal(60, 20, n_samples),
        'ILD_log10': np.random.normal(0.6, 0.2, n_samples),
        'DeltaPHI': np.random.normal(3, 2, n_samples),
        'PHIND': np.random.normal(13, 5, n_samples),
        'PE': np.random.normal(3.5, 1, n_samples),
        'NM_M': np.random.choice([1, 2], n_samples),
        'RELPOS': np.linspace(1, 0, n_samples)
    }
    
    # Ensure values are within realistic ranges
    data['GR'] = np.clip(data['GR'], 10, 200)
    data['ILD_log10'] = np.clip(data['ILD_log10'], 0.1, 1.5)
    data['DeltaPHI'] = np.clip(data['DeltaPHI'], -20, 20)
    data['PHIND'] = np.clip(data['PHIND'], 0.5, 30)
    data['PE'] = np.clip(data['PE'], 0.2, 8)
    
    return pd.DataFrame(data)

def main():
    """
    Main demo function
    """
    print("=" * 60)
    print("RESERVOIR CHARACTERIZATION ML - DEMO")
    print("=" * 60)
    
    # Create sample data
    print("\n1. Creating sample well log data...")
    sample_data = create_sample_data()
    print(f"Created {len(sample_data)} samples")
    print("\nSample data:")
    print(sample_data.head())
    
    # Load model artifacts
    print("\n2. Loading trained model...")
    try:
        model, scaler, metadata = load_model_artifacts()
        print(f"Model loaded: {metadata['model_name']}")
        print(f"Model accuracy: {metadata['accuracy']:.4f}")
        print(f"Features: {metadata['feature_columns']}")
    except FileNotFoundError:
        print("Model artifacts not found. Please run the main notebook first.")
        return
    
    # Make predictions
    print("\n3. Making predictions...")
    predictions = predict_facies(sample_data)
    
    print("\nPrediction results:")
    results_summary = predictions[['Depth', 'Predicted_Facies', 'Predicted_Name', 'Confidence']].head(10)
    print(results_summary)
    
    # Analyze predictions
    print("\n4. Analyzing predictions...")
    facies_distribution = predictions['Predicted_Name'].value_counts()
    print("\nPredicted facies distribution:")
    print(facies_distribution)
    
    # Calculate confidence statistics
    avg_confidence = predictions['Confidence'].mean()
    min_confidence = predictions['Confidence'].min()
    max_confidence = predictions['Confidence'].max()
    
    print(f"\nConfidence statistics:")
    print(f"Average confidence: {avg_confidence:.4f}")
    print(f"Min confidence: {min_confidence:.4f}")
    print(f"Max confidence: {max_confidence:.4f}")
    
    # Create visualizations
    print("\n5. Creating visualizations...")
    
    # Add well name for plotting
    predictions['Well Name'] = 'DEMO_WELL'
    
    try:
        # Create well log plot
        fig = create_well_log_plot(predictions, "- Predicted Facies")
        print("Well log plot created successfully!")
        
        # Show facies distribution
        from utilities import create_facies_distribution_plot
        fig2 = create_facies_distribution_plot(predictions)
        print("Facies distribution plot created successfully!")
        
        import matplotlib.pyplot as plt
        plt.show()
        
    except Exception as e:
        print(f"Error creating plots: {e}")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    # Save predictions
    output_file = 'demo_predictions.csv'
    predictions.to_csv(output_file, index=False)
    print(f"\nPredictions saved to: {output_file}")
    
    return predictions

if __name__ == "__main__":
    # Run demo
    results = main()
    
    print("\nNext steps:")
    print("1. Run the main notebook to train the model")
    print("2. Use predict_facies() function with your own data")
    print("3. Explore the utilities.py module for additional functions")
    print("4. Check the README.md for detailed documentation")
