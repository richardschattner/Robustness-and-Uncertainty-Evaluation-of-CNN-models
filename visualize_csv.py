"""
Visualization utilities for model comparison CSV data.
Provides multiple visualizations tailored to the data structure where:
- Baseline & Calibrated have: accuracy, confidence, ece, energy, entropy, loss
- Ensemble & MC_Dropout have: accuracy, confidence, ece, energy, predictive_entropy, mutual_information, loss
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path


def _parse_config_from_path(csv_path):
    """
    Parse model configuration from CSV path.
    
    Examples:
        "validation_results/resnet18_corr1_aug_mixup_comparison.csv" 
        -> "Corruption List 1, Mixup, Data augmentation"
        
        "validation_results/resnet18_baseline_comparison.csv"
        -> "No Corruptions, No Mixup, No Data Augmentation"
    
    Returns:
        str: Configuration string for display
    """
    filename = Path(csv_path).stem  # Get filename without extension
    
    # Extract the model part (everything before "_comparison")
    if "_comparison" in filename:
        model_config = filename.split("_comparison")[0]
    else:
        model_config = filename
    
    # Parse configuration
    has_corruption = "corr" in model_config
    has_mixup = "mixup" in model_config
    has_aug = "aug" in model_config
    
    # Build configuration string
    config_parts = []
    
    # Corruption
    if has_corruption:
        # Extract corruption number (e.g., "corr1" -> "1")
        import re
        corr_match = re.search(r'corr(\d+)', model_config)
        if corr_match:
            corr_num = corr_match.group(1)
            config_parts.append(f"Corruption List {corr_num}")
    else:
        config_parts.append("No Corruptions")
    
    # Mixup
    if has_mixup:
        config_parts.append("Mixup")
    else:
        config_parts.append("No Mixup")
    
    # Data Augmentation
    if has_aug:
        config_parts.append("Data augmentation")
    else:
        config_parts.append("No Data Augmentation")
    
    return ", ".join(config_parts)


def plot_accuracy_across_corruptions(csv_path, figsize=(14, 6)):
    """
    Plot accuracy across different corruption types for all models.
    
    Shows how each model's accuracy degrades under different corruptions.
    Includes clean data as first point for reference.
    """
    df = pd.read_csv(csv_path)
    
    # Filter to accuracy metric only
    accuracy_df = df[df['metric'] == 'accuracy'].copy()
    
    # Separate clean and corrupted
    clean_acc = accuracy_df[accuracy_df['split'] == 'normal'].copy()
    corr_acc = accuracy_df[accuracy_df['split'] == 'corruption'].copy()
    
    # Extract corruption type name (remove the _# suffix)
    corr_acc['corruption_type'] = corr_acc['corruption'].str.replace(r'_\d+$', '', regex=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    models = sorted(accuracy_df['model'].unique())
    colors = {'Baseline': '#1f77b4', 'Calibrated': '#ff7f0e', 'Ensemble': '#2ca02c', 'MC_Dropout': '#d62728'}
    
    # Plot clean accuracy as starting point
    for model in models:
        clean_val = clean_acc[clean_acc['model'] == model]['value'].values
        if len(clean_val) > 0:
            ax.scatter([0], clean_val, s=100, color=colors.get(model, 'gray'), 
                      marker='o', label=model, alpha=0.7, zorder=3)
    
    # Plot corruptions grouped by type
    corruption_types = sorted(corr_acc['corruption_type'].unique())
    x_positions = np.arange(1, len(corruption_types) + 1)
    
    for i, model in enumerate(models):
        model_data = corr_acc[corr_acc['model'] == model]
        
        # Get accuracy values in the same order as corruption_types
        acc_values = []
        for corr_type in corruption_types:
            val = model_data[model_data['corruption_type'] == corr_type]['value'].values
            acc_values.append(val[0] if len(val) > 0 else np.nan)
        
        offset = (i - len(models) / 2) * 0.15  # Spread models out horizontally
        ax.plot(x_positions + offset, acc_values, 'o-', color=colors.get(model, 'gray'),
               linewidth=2, markersize=6, alpha=0.7)
    
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% baseline')
    ax.set_xlabel('Corruption Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    
    # Add title with configuration subtitle
    config_text = _parse_config_from_path(csv_path)
    ax.set_title(f'{config_text}\n\nModel Accuracy Across Different Corruptions', 
                fontsize=14, fontweight='bold')
    
    ax.set_xticks([0] + list(x_positions))
    ax.set_xticklabels(['Clean'] + [c.replace('_', ' ').title() for c in corruption_types], 
                       rotation=45, ha='right')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    return fig, ax


def plot_uncertainty_metrics(csv_path, figsize=(14, 6)):
    """
    Compare uncertainty metrics across models and corruptions.
    
    For Baseline/Calibrated: entropy
    For Ensemble/MC_Dropout: predictive_entropy and mutual_information
    """
    df = pd.read_csv(csv_path)
    config_text = _parse_config_from_path(csv_path)
    
    # Separate deterministic and stochastic models
    det_models = df[df['model'].isin(['Baseline', 'Calibrated'])]
    stoch_models = df[df['model'].isin(['Ensemble', 'MC_Dropout'])]
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(config_text, fontsize=11, fontweight='normal', y=0.98)
    
    # Plot 1: Entropy (for all deterministic models)
    ax1 = axes[0]
    entropy_df = det_models[det_models['metric'] == 'entropy'].copy()
    
    clean_entropy = entropy_df[entropy_df['split'] == 'normal']
    corr_entropy = entropy_df[entropy_df['split'] == 'corruption']
    
    corr_entropy['corruption_type'] = corr_entropy['corruption'].str.replace(r'_\d+$', '', regex=True)
    
    models = ['Baseline', 'Calibrated']
    colors = {'Baseline': '#1f77b4', 'Calibrated': '#ff7f0e'}
    
    corruption_types = sorted(corr_entropy['corruption_type'].unique())
    x_pos = np.arange(len(corruption_types))
    width = 0.35
    
    for i, model in enumerate(models):
        model_data = corr_entropy[corr_entropy['model'] == model]
        values = [model_data[model_data['corruption_type'] == ct]['value'].values[0] 
                 if len(model_data[model_data['corruption_type'] == ct]) > 0 else np.nan
                 for ct in corruption_types]
        ax1.bar(x_pos + i * width, values, width, label=model, color=colors[model], alpha=0.7)
    
    ax1.set_xlabel('Corruption Type', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Entropy', fontsize=11, fontweight='bold')
    ax1.set_title('Entropy: Baseline vs Calibrated', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos + width / 2)
    ax1.set_xticklabels([c.replace('_', ' ').title() for c in corruption_types], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Predictive Entropy & Mutual Information (for stochastic models)
    ax2 = axes[1]
    
    pe_df = stoch_models[stoch_models['metric'] == 'predictive_entropy'].copy()
    mi_df = stoch_models[stoch_models['metric'] == 'mutual_information'].copy()
    
    pe_df['corruption_type'] = pe_df['corruption'].str.replace(r'_\d+$', '', regex=True)
    mi_df['corruption_type'] = mi_df['corruption'].str.replace(r'_\d+$', '', regex=True)
    
    models = ['Ensemble', 'MC_Dropout']
    colors_stoch = {'Ensemble': '#2ca02c', 'MC_Dropout': '#d62728'}
    
    corruption_types = sorted(pe_df['corruption_type'].unique())
    x_pos = np.arange(len(corruption_types))
    width = 0.35
    
    for i, model in enumerate(models):
        model_pe = pe_df[pe_df['model'] == model]
        values = [model_pe[model_pe['corruption_type'] == ct]['value'].values[0]
                 if len(model_pe[model_pe['corruption_type'] == ct]) > 0 else np.nan
                 for ct in corruption_types]
        ax2.bar(x_pos + i * width, values, width, label=f'{model} (P.E.)', 
               color=colors_stoch[model], alpha=0.7)
    
    ax2.set_xlabel('Corruption Type', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Predictive Entropy', fontsize=11, fontweight='bold')
    ax2.set_title('Predictive Entropy: Ensemble vs MC Dropout', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos + width / 2)
    ax2.set_xticklabels([c.replace('_', ' ').title() for c in corruption_types], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig, axes


def plot_confidence_vs_accuracy(csv_path, figsize=(14, 8)):
    """
    Scatter plot: Confidence vs Accuracy for each model.
    Each point represents a (model, corruption) pair.
    Color by model, marker size by prediction difficulty.
    """
    df = pd.read_csv(csv_path)
    config_text = _parse_config_from_path(csv_path)
    
    # Get accuracy and confidence for each model-corruption pair
    accuracy_df = df[df['metric'] == 'accuracy'][['corruption', 'model', 'value']].rename(columns={'value': 'accuracy'})
    confidence_df = df[df['metric'] == 'confidence'][['corruption', 'model', 'value']].rename(columns={'value': 'confidence'})
    
    merged = pd.merge(accuracy_df, confidence_df, on=['corruption', 'model'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = {'Baseline': '#1f77b4', 'Calibrated': '#ff7f0e', 'Ensemble': '#2ca02c', 'MC_Dropout': '#d62728'}
    
    for model in sorted(merged['model'].unique()):
        model_data = merged[merged['model'] == model]
        ax.scatter(model_data['confidence'], model_data['accuracy'], 
                  label=model, color=colors.get(model, 'gray'), s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration', alpha=0.5)
    
    ax.set_xlabel('Confidence', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title(f'{config_text}\n\nCalibration Analysis: Confidence vs Accuracy', 
                fontsize=14, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    return fig, ax


def plot_error_vs_entropy(csv_path, figsize=(14, 8)):
    """
    Scatter plot: Error Rate vs Entropy/Predictive Entropy.
    Shows how well uncertainty metrics correlate with actual errors.
    """
    df = pd.read_csv(csv_path)
    config_text = _parse_config_from_path(csv_path)
    
    # Calculate error rate
    accuracy_df = df[df['metric'] == 'accuracy'][['corruption', 'model', 'split', 'value']].rename(columns={'value': 'accuracy'})
    accuracy_df['error_rate'] = 1 - accuracy_df['accuracy']
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(config_text, fontsize=11, fontweight='normal', y=0.98)
    
    # Plot 1: Error vs Entropy (Baseline & Calibrated)
    ax1 = axes[0]
    entropy_df = df[df['metric'] == 'entropy'][['corruption', 'model', 'split', 'value']].rename(columns={'value': 'entropy'})
    
    det_errors = accuracy_df[accuracy_df['model'].isin(['Baseline', 'Calibrated'])].copy()
    det_entropy = entropy_df[entropy_df['model'].isin(['Baseline', 'Calibrated'])].copy()
    
    merged_det = pd.merge(det_errors, det_entropy, on=['corruption', 'model', 'split'])
    
    colors = {'Baseline': '#1f77b4', 'Calibrated': '#ff7f0e'}
    for model in sorted(merged_det['model'].unique()):
        model_data = merged_det[merged_det['model'] == model]
        ax1.scatter(model_data['entropy'], model_data['error_rate'],
                   label=model, color=colors[model], s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Add linear regression line
    from scipy import stats
    x_data = merged_det['entropy'].values
    y_data = merged_det['error_rate'].values
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_data, y_data)
    x_line = np.array([x_data.min(), x_data.max()])
    y_line = slope * x_line + intercept
    ax1.plot(x_line, y_line, 'k-', linewidth=1.5, alpha=0.7, 
             label=f'Linear fit (R²={r_value**2:.3f})')
    
    ax1.set_xlabel('Entropy', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Error Rate', fontsize=11, fontweight='bold')
    ax1.set_title('Error vs Entropy (Deterministic Models)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Error vs Predictive Entropy (Ensemble & MC_Dropout)
    ax2 = axes[1]
    pe_df = df[df['metric'] == 'predictive_entropy'][['corruption', 'model', 'split', 'value']].rename(columns={'value': 'predictive_entropy'})
    
    stoch_errors = accuracy_df[accuracy_df['model'].isin(['Ensemble', 'MC_Dropout'])].copy()
    stoch_pe = pe_df[pe_df['model'].isin(['Ensemble', 'MC_Dropout'])].copy()
    
    merged_stoch = pd.merge(stoch_errors, stoch_pe, on=['corruption', 'model', 'split'])
    
    colors = {'Ensemble': '#2ca02c', 'MC_Dropout': '#d62728'}
    for model in sorted(merged_stoch['model'].unique()):
        model_data = merged_stoch[merged_stoch['model'] == model]
        ax2.scatter(model_data['predictive_entropy'], model_data['error_rate'],
                   label=model, color=colors[model], s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Add linear regression line
    x_data = merged_stoch['predictive_entropy'].values
    y_data = merged_stoch['error_rate'].values
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_data, y_data)
    x_line = np.array([x_data.min(), x_data.max()])
    y_line = slope * x_line + intercept
    ax2.plot(x_line, y_line, 'k-', linewidth=1.5, alpha=0.7,
             label=f'Linear fit (R²={r_value**2:.3f})')
    
    ax2.set_xlabel('Predictive Entropy', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Error Rate', fontsize=11, fontweight='bold')
    ax2.set_title('Error vs Predictive Entropy (Stochastic Models)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    return fig, axes


def plot_model_metrics_heatmap(csv_path, metric='ece', figsize=(12, 6)):
    """
    Heatmap showing a specific metric across models and corruptions.
    
    Args:
        metric: str, the metric to visualize (e.g., 'accuracy', 'ece', 'entropy', 'predictive_entropy')
    """
    df = pd.read_csv(csv_path)
    config_text = _parse_config_from_path(csv_path)
    
    # Filter to the metric
    metric_df = df[df['metric'] == metric].copy()
    
    # Separate clean and corrupted
    clean = metric_df[metric_df['split'] == 'normal']
    corrupted = metric_df[metric_df['split'] == 'corruption'].copy()
    
    # Extract corruption type
    corrupted['corruption_type'] = corrupted['corruption'].str.replace(r'_\d+$', '', regex=True)
    
    # Pivot to get corruption types as columns, models as rows
    pivot_data = corrupted.pivot_table(index='model', columns='corruption_type', values='value', aggfunc='mean')
    
    # Add clean as a column at the beginning
    clean_dict = {}
    for model in pivot_data.index:
        clean_val = clean[clean['model'] == model]['value'].values
        if len(clean_val) > 0:
            clean_dict[model] = clean_val[0]
    
    # Insert clean column if we have data
    if clean_dict:
        pivot_data.insert(0, 'Clean', pd.Series(clean_dict))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='RdYlGn_r' if metric == 'ece' else 'viridis',
               cbar_kws={'label': metric.title()}, ax=ax)
    
    ax.set_title(f'{config_text}\n\n{metric.title()} Heatmap: Models vs Corruptions', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Corruption Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('Model', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig, ax


def plot_mutual_information(csv_path, figsize=(12, 6)):
    """
    Plot mutual information for Ensemble and MC_Dropout models.
    Shows how much disagreement there is in the ensemble/MC samples.
    
    Note: MC_Dropout values are typically near-zero (~1e-10), so they may not be visible
    on the same scale as Ensemble values. This is expected behavior.
    """
    df = pd.read_csv(csv_path)
    config_text = _parse_config_from_path(csv_path)
    
    # Filter to mutual information metric
    mi_df = df[df['metric'] == 'mutual_information'].copy()
    
    # Separate clean and corrupted
    clean_mi = mi_df[mi_df['split'] == 'normal']
    corr_mi = mi_df[mi_df['split'] == 'corruption'].copy()
    
    corr_mi['corruption_type'] = corr_mi['corruption'].str.replace(r'_\d+$', '', regex=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(config_text, fontsize=11, fontweight='normal', y=0.98)
    
    # Plot 1: Both models on same scale (MC_Dropout will be barely visible)
    ax1 = axes[0]
    
    models = ['Ensemble', 'MC_Dropout']
    colors = {'Ensemble': '#2ca02c', 'MC_Dropout': '#d62728'}
    
    corruption_types = sorted(corr_mi['corruption_type'].unique())
    x_pos = np.arange(len(corruption_types))
    width = 0.35
    
    for i, model in enumerate(models):
        model_data = corr_mi[corr_mi['model'] == model]
        values = [model_data[model_data['corruption_type'] == ct]['value'].values[0]
                 if len(model_data[model_data['corruption_type'] == ct]) > 0 else np.nan
                 for ct in corruption_types]
        # Position bars correctly: offset = (i - 0.5) * width centers them around x_pos
        offset = (i - 0.5) * width
        ax1.bar(x_pos + offset, values, width, label=model, color=colors[model], alpha=0.7)
    
    ax1.set_xlabel('Corruption Type', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mutual Information', fontsize=11, fontweight='bold')
    ax1.set_title('Ensemble vs MC_Dropout Disagreement (Same Scale)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([c.replace('_', ' ').title() for c in corruption_types], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Ensemble only (to see the actual values clearly)
    ax2 = axes[1]
    
    ensemble_data = corr_mi[corr_mi['model'] == 'Ensemble']
    values_ensemble = [ensemble_data[ensemble_data['corruption_type'] == ct]['value'].values[0]
                      if len(ensemble_data[ensemble_data['corruption_type'] == ct]) > 0 else np.nan
                      for ct in corruption_types]
    
    ax2.bar(x_pos, values_ensemble, width=0.6, label='Ensemble', color='#2ca02c', alpha=0.7)
    
    ax2.set_xlabel('Corruption Type', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mutual Information', fontsize=11, fontweight='bold')
    ax2.set_title('Ensemble Disagreement Detail', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([c.replace('_', ' ').title() for c in corruption_types], rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig, axes


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("CSV Visualization Utilities")
        print("=" * 60)
        print("\nUsage: python visualize_csv.py <csv_path> [plot_type]")
        print("\nAvailable plot types:")
        print("  1. accuracy           - Accuracy across corruptions")
        print("  2. uncertainty        - Uncertainty metrics comparison")
        print("  3. calibration        - Confidence vs Accuracy")
        print("  4. error_entropy      - Error rate vs uncertainty metrics")
        print("  5. heatmap [metric]   - Heatmap of any metric (default: ece)")
        print("  6. mutual_info        - Ensemble disagreement")
        print("  7. all                - Generate all plots")
        print("\nExample:")
        print("  python visualize_csv.py validation_results/resnet18_corr1_aug_mixup_comparison.csv accuracy")
        print("  python visualize_csv.py validation_results/resnet18_corr1_aug_mixup_comparison.csv heatmap accuracy")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    plot_type = sys.argv[2] if len(sys.argv) > 2 else 'all'
    
    print(f"Visualizing: {csv_path}")
    
    if plot_type == 'accuracy' or plot_type == 'all':
        print("\n[1/6] Generating accuracy plot...")
        fig, _ = plot_accuracy_across_corruptions(csv_path)
        plt.show()
    
    if plot_type == 'uncertainty' or plot_type == 'all':
        print("\n[2/6] Generating uncertainty metrics plot...")
        fig, _ = plot_uncertainty_metrics(csv_path)
        plt.show()
    
    if plot_type == 'calibration' or plot_type == 'all':
        print("\n[3/6] Generating calibration plot...")
        fig, _ = plot_confidence_vs_accuracy(csv_path)
        plt.show()
    
    if plot_type == 'error_entropy' or plot_type == 'all':
        print("\n[4/6] Generating error vs entropy plot...")
        fig, _ = plot_error_vs_entropy(csv_path)
        plt.show()
    
    if plot_type.startswith('heatmap') or plot_type == 'all':
        metric = sys.argv[3] if len(sys.argv) > 3 else 'ece'
        print(f"\n[5/6] Generating {metric} heatmap...")
        fig, _ = plot_model_metrics_heatmap(csv_path, metric=metric)
        plt.show()
    
    if plot_type == 'mutual_info' or plot_type == 'all':
        print("\n[6/6] Generating mutual information plot...")
        fig, _ = plot_mutual_information(csv_path)
        plt.show()
    
    if plot_type == 'all':
        print("\n✓ All visualizations complete!")
