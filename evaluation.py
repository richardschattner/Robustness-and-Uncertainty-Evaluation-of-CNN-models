import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torchmetrics import MeanMetric, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, CalibrationError

from engine import get_eval_corruptor
"""
Contains:
evaluation pipeline to test model performance and robustness.
    It computes:
        - loss (if criterion provided)
        - accuracy
        - avg max-softmax confidence
        - avg entropy
        - avg energy score
        - ECE
"""


def get_metrics_collection(stochastic = False, num_classes:  int = 10, n_bins: int = 15, device: str = "cuda"):
    """
    Create a MetricCollection for the evaluation metrics.
    If stochastic is True, includes predictive entropy and mutual information.
    Otherwise includes standard entropy.
    """
    metric_dict = {
            "loss": MeanMetric(),  # expects scalar/tensor loss (mean over batch recommended)
            "accuracy": MulticlassAccuracy(num_classes=num_classes),
            "ece": CalibrationError(task="multiclass", num_classes=num_classes, n_bins=n_bins),
            "confidence": MeanMetric(),
            "energy": MeanMetric(),
        }
    if stochastic:
        metric_dict["predictive_entropy"] = MeanMetric()
        metric_dict["mutual_information"] = MeanMetric()
    else:
        metric_dict["entropy"] = MeanMetric()

    metrics = MetricCollection(metric_dict).to(device)

    return metrics

def _to_native(v):
    """Convert single-tensor / scalar results to native python types for DataFrame consumption."""
    if torch.is_tensor(v):
        if v.numel() == 1:
            return v.item()
        else:
            return v.detach().cpu().numpy()
    return v

def _compute_calibration_curve(confidences_list, accuracies_list, bin_edges):
    """
    Compute reliability diagram data: bin predictions by confidence and compute average accuracy per bin.
    
    Args:
        confidences_list: list of confidence tensors (one per batch)
        accuracies_list: list of accuracy tensors (one per batch, 0/1 for each sample)
        bin_edges: tensor of bin edges (from 0 to 1)
    
    Returns:
        dict with keys: "bin_centers", "accuracies", "counts"
            - bin_centers: center confidence of each bin
            - accuracies: average accuracy in each bin (NaN if no samples in bin)
            - counts: number of samples in each bin
    """
    confidences = torch.cat(confidences_list, dim=0)
    accuracies = torch.cat(accuracies_list, dim=0)
    
    n_bins = len(bin_edges) - 1
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_accuracies = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        count = mask.sum().item()
        bin_counts.append(count)
        
        if count > 0:
            bin_acc = accuracies[mask].mean().item()
        else:
            bin_acc = float('nan')
        bin_accuracies.append(bin_acc)
    
    return {
        "bin_centers": bin_centers.cpu().numpy(),
        "accuracies": bin_accuracies,
        "counts": bin_counts
    }

# TODO Test plotting functions
def plot_calibration_curve(calibration_data, title="Calibration Curve", ax=None):
    """
    Plot a reliability diagram (calibration curve) from calibration data.
    
    Args:
        calibration_data: dict with keys "bin_centers", "accuracies", "counts"
            (from _compute_calibration_curve or results["normal"]["calibration"])
        title: str, title for the plot
        ax: matplotlib.axes.Axes, optional. If None, creates a new figure
    
    Returns:
        fig, ax: matplotlib figure and axes objects
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.get_figure()
    
    bin_centers = calibration_data["bin_centers"]
    accuracies = calibration_data["accuracies"]
    counts = calibration_data["counts"]
    
    # Filter out NaN values AND bins with fewer than 3 samples
    valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                     if not np.isnan(acc) and count >= 3]
    valid_bin_centers = bin_centers[valid_indices] if len(valid_indices) > 0 else bin_centers
    valid_accuracies = [accuracies[i] for i in valid_indices]
    valid_counts = [counts[i] for i in valid_indices]
    
    # Plot the perfect calibration line (y=x) first
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label="Perfect Calibration")
    
    # Plot the calibration curve as a blue line
    # Interpolate NaN values to create a continuous line
    if len(valid_bin_centers) > 0:
        # Create interpolated line through valid points
        ax.plot(valid_bin_centers, valid_accuracies, 'b-', linewidth=2, label="Model", marker='o', markersize=4)
    
    # Formatting
    ax.set_xlabel("Confidence", fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlim([-0.05, 1.05])
    ax.set_ylim([-0.05, 1.05])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_aspect('equal')
    
    return fig, ax

def plot_calibration_curves_comparison(results_uncalibrated, results_calibrated, model_name=None, figsize=(16, 10)):
    """
    Plot calibration curves for clean and corrupted data in a 3x5 grid (14 subplots total).
    Compares uncalibrated vs calibrated model on the same subplots.
    
    Args:
        results_uncalibrated: dict from evaluation_pipeline for uncalibrated model
        results_calibrated: dict from evaluation_pipeline for calibrated model
        model_name: str, optional. Name of the model (displayed as title)
        figsize: tuple, figure size
    
    Returns:
        fig, axes: matplotlib figure and axes 2D array
    """
    # Create 3x5 grid (14 subplots)
    fig, axes = plt.subplots(3, 5, figsize=figsize)
    axes_flat = axes.flatten()  # Flatten for easier indexing
    
    # Add overall title if model_name is provided
    if model_name is not None:
        fig.suptitle(model_name, fontsize=16, fontweight='bold', y=0.995)
    
    # Plot clean data in first subplot
    if "calibration" in results_uncalibrated["normal"] and "calibration" in results_calibrated["normal"]:
        ax = axes_flat[0]
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label="Perfect Calibration")
        
        # Uncalibrated model
        cal_data_uncal = results_uncalibrated["normal"]["calibration"]
        bin_centers = cal_data_uncal["bin_centers"]
        accuracies = cal_data_uncal["accuracies"]
        counts = cal_data_uncal["counts"]
        valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                        if not np.isnan(acc) and count >= 3]
        if len(valid_indices) > 0:
            valid_bin_centers = bin_centers[valid_indices]
            valid_accuracies = [accuracies[i] for i in valid_indices]
            ax.plot(valid_bin_centers, valid_accuracies, 'b-', linewidth=2, label="Uncalibrated", marker='o', markersize=4)
        
        # Calibrated model
        cal_data_cal = results_calibrated["normal"]["calibration"]
        bin_centers = cal_data_cal["bin_centers"]
        accuracies = cal_data_cal["accuracies"]
        counts = cal_data_cal["counts"]
        valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                        if not np.isnan(acc) and count >= 3]
        if len(valid_indices) > 0:
            valid_bin_centers = bin_centers[valid_indices]
            valid_accuracies = [accuracies[i] for i in valid_indices]
            ax.plot(valid_bin_centers, valid_accuracies, 'r-', linewidth=2, label="Calibrated", marker='s', markersize=4)
        
        # Formatting
        ax.set_xlabel("Confidence", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_title("Clean Data", fontsize=11, fontweight='bold')
        ax.set_xlim([-0.05, 1.05])
        ax.set_ylim([-0.05, 1.05])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=9)
        ax.set_aspect('equal')
    
    # Plot corruptions (13 total, indices 1-13)
    corruption_results_uncal = results_uncalibrated.get("corruption", {})
    corruption_results_cal = results_calibrated.get("corruption", {})
    plot_idx = 1
    
    for corruption_key in sorted(corruption_results_uncal.keys()):
        if plot_idx >= 14:  # Only plot 14 total (index 0-13)
            break
        
        corruption_data_uncal = corruption_results_uncal.get(corruption_key, {})
        corruption_data_cal = corruption_results_cal.get(corruption_key, {})
        
        cal_data_uncal = corruption_data_uncal.get("calibration")
        cal_data_cal = corruption_data_cal.get("calibration")
        params = corruption_data_uncal.get("params", {})
        
        if cal_data_uncal is not None and cal_data_cal is not None:
            ax = axes_flat[plot_idx]
            
            # Perfect calibration line
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label="Perfect Calibration")
            
            # Uncalibrated model
            bin_centers = cal_data_uncal["bin_centers"]
            accuracies = cal_data_uncal["accuracies"]
            counts = cal_data_uncal["counts"]
            valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                            if not np.isnan(acc) and count >= 3]
            if len(valid_indices) > 0:
                valid_bin_centers = bin_centers[valid_indices]
                valid_accuracies = [accuracies[i] for i in valid_indices]
                ax.plot(valid_bin_centers, valid_accuracies, 'b-', linewidth=2, label="Uncalibrated", marker='o', markersize=3)
            
            # Calibrated model
            bin_centers = cal_data_cal["bin_centers"]
            accuracies = cal_data_cal["accuracies"]
            counts = cal_data_cal["counts"]
            valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                            if not np.isnan(acc) and count >= 3]
            if len(valid_indices) > 0:
                valid_bin_centers = bin_centers[valid_indices]
                valid_accuracies = [accuracies[i] for i in valid_indices]
                ax.plot(valid_bin_centers, valid_accuracies, 'r-', linewidth=2, label="Calibrated", marker='s', markersize=3)
            
            # Build title with corruption name and parameters
            corruption_base_name = "_".join(corruption_key.split("_")[:-1])
            corruption_name = corruption_base_name.replace("_", " ").title()
            
            if isinstance(params, dict):
                param_str = ", ".join([f"{k}={v}" for k, v in params.items()])
                title = f"{corruption_name}\n({param_str})"
            else:
                title = corruption_name
            
            # Formatting
            ax.set_xlabel("Confidence", fontsize=10)
            ax.set_ylabel("Accuracy", fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.set_xlim([-0.05, 1.05])
            ax.set_ylim([-0.05, 1.05])
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right', fontsize=8)
            ax.set_aspect('equal')
            
            plot_idx += 1
    
    # Hide any unused subplots
    for idx in range(plot_idx, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    plt.tight_layout()
    return fig, axes


def plot_calibration_curves_comparison_four_models(results_resnet, results_resnet_cal, results_ensemble, results_mcdropout, model_name=None, figsize=(16, 10)):
    """
    Plot calibration curves for clean and corrupted data in a 3x5 grid (14 subplots total).
    Compares four models on the same subplots:
      - ResNet18 (uncalibrated, blue)
      - ResNet18 Calibrated (red)
      - Deep Ensemble (green)
      - MC Dropout (orange)
    
    Args:
        results_resnet: dict from evaluation_pipeline for uncalibrated ResNet18
        results_resnet_cal: dict from evaluation_pipeline for calibrated ResNet18
        results_ensemble: dict from evaluation_pipeline for Deep Ensemble
        results_mcdropout: dict from evaluation_pipeline for MC Dropout
        model_name: str, optional. Name of the model (displayed as title)
        figsize: tuple, figure size
    
    Returns:
        fig, axes: matplotlib figure and axes 2D array
    """
    # Create 3x5 grid (14 subplots)
    fig, axes = plt.subplots(3, 5, figsize=figsize)
    axes_flat = axes.flatten()  # Flatten for easier indexing
    
    # Add overall title if model_name is provided
    if model_name is not None:
        fig.suptitle(model_name, fontsize=16, fontweight='bold', y=0.995)
    
    # Plot clean data in first subplot
    if all("calibration" in results[split] for results in [results_resnet, results_resnet_cal, results_ensemble, results_mcdropout] for split in ["normal"]):
        ax = axes_flat[0]
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label="Perfect Calibration")
        
        models_data = [
            (results_resnet["normal"]["calibration"], 'b-', 'o', "ResNet18"),
            (results_resnet_cal["normal"]["calibration"], 'r-', 's', "ResNet18 Cal"),
            (results_ensemble["normal"]["calibration"], 'g-', '^', "Ensemble"),
            (results_mcdropout["normal"]["calibration"], 'orange', 'd', "MC Dropout"),
        ]
        
        for cal_data, color, marker, label in models_data:
            bin_centers = cal_data["bin_centers"]
            accuracies = cal_data["accuracies"]
            counts = cal_data["counts"]
            valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                            if not np.isnan(acc) and count >= 3]
            if len(valid_indices) > 0:
                valid_bin_centers = bin_centers[valid_indices]
                valid_accuracies = [accuracies[i] for i in valid_indices]
                ax.plot(valid_bin_centers, valid_accuracies, color, linewidth=2, label=label, marker=marker, markersize=4)
        
        # Formatting
        ax.set_xlabel("Confidence", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_title("Clean Data", fontsize=11, fontweight='bold')
        ax.set_xlim([-0.05, 1.05])
        ax.set_ylim([-0.05, 1.05])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)
        ax.set_aspect('equal')
    
    # Plot corruptions (13 total, indices 1-13)
    corruption_results = [results_resnet.get("corruption", {}), 
                         results_resnet_cal.get("corruption", {}),
                         results_ensemble.get("corruption", {}),
                         results_mcdropout.get("corruption", {})]
    
    plot_idx = 1
    
    for corruption_key in sorted(corruption_results[0].keys()):
        if plot_idx >= 14:  # Only plot 14 total (index 0-13)
            break
        
        # Gather calibration data for all models
        cal_datas = [
            corruption_results[i].get(corruption_key, {}).get("calibration") 
            for i in range(4)
        ]
        
        params = corruption_results[0].get(corruption_key, {}).get("params", {})
        
        if all(cal_data is not None for cal_data in cal_datas):
            ax = axes_flat[plot_idx]
            
            # Perfect calibration line
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label="Perfect Calibration")
            
            models_data = [
                (cal_datas[0], 'b-', 'o', "ResNet18"),
                (cal_datas[1], 'r-', 's', "ResNet18 Cal"),
                (cal_datas[2], 'g-', '^', "Ensemble"),
                (cal_datas[3], 'orange', 'd', "MC Dropout"),
            ]
            
            for cal_data, color, marker, label in models_data:
                bin_centers = cal_data["bin_centers"]
                accuracies = cal_data["accuracies"]
                counts = cal_data["counts"]
                valid_indices = [i for i, (acc, count) in enumerate(zip(accuracies, counts)) 
                                if not np.isnan(acc) and count >= 3]
                if len(valid_indices) > 0:
                    valid_bin_centers = bin_centers[valid_indices]
                    valid_accuracies = [accuracies[i] for i in valid_indices]
                    ax.plot(valid_bin_centers, valid_accuracies, color, linewidth=2, label=label, marker=marker, markersize=3)
            
            # Build title with corruption name and parameters
            corruption_base_name = "_".join(corruption_key.split("_")[:-1])
            corruption_name = corruption_base_name.replace("_", " ").title()
            
            if isinstance(params, dict):
                param_str = ", ".join([f"{k}={v}" for k, v in params.items()])
                title = f"{corruption_name}\n({param_str})"
            else:
                title = corruption_name
            
            # Formatting
            ax.set_xlabel("Confidence", fontsize=10)
            ax.set_ylabel("Accuracy", fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.set_xlim([-0.05, 1.05])
            ax.set_ylim([-0.05, 1.05])
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right', fontsize=7)
            ax.set_aspect('equal')
            
            plot_idx += 1
    
    # Hide any unused subplots
    for idx in range(plot_idx, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    plt.tight_layout()
    return fig, axes

@torch.no_grad()
def evaluation_pipeline(
    model: torch.nn.Module,
    data_loader,
    criterion,
    num_classes,
    corruptor=None,
    device = "cpu",
    n_bins = 15,
    calibration_curve = False,
    stochastic = True
):
    """
    Evaluate model on clean data and each corruption using torchmetrics, returning both:
      - results (nested dict)

    Parameters:
    - model: returns logits (torch.nn.Module)
    - data_loader: yields (x, y)
    - criterion: loss function (prefer reduction='mean')
    - num_classes: int
    - corruptor: if provided, must implement .eval(), .corruptions, and __call__(x, y) -> tensor (B, N_corr, C, H, W)
    - calibration_curve: if True, compute reliability diagram data (confidence bins vs accuracy)
    - is_ensemble: handle case when model is ensemble, additionally compute variance of predictions across ensemble members
    """
    model.to(device)

    # Build metrics for clean data
    metrics_clean = get_metrics_collection(stochastic=stochastic, num_classes=num_classes, n_bins=n_bins, device=device)

    # Initialize calibration curve data (if needed)
    if calibration_curve:
        calibration_data_clean = {
            "confidences": [],
            "accuracies": [],
            "bin_edges": torch.linspace(0, 1, n_bins + 1)
        }
    else:
        calibration_data_clean = None

    # Initialize per-corruption metrics
    corruption_params = {} 
    corruption_metrics = {}
    corruption_calibration_data = {}
    if corruptor is not None:
        corruptor.eval()
        corruption_list = corruptor.corruptions
        # Create unique keys for each (corruption_type, severity) pair
        for idx, (corruption_type, c_param) in enumerate(corruption_list):
            # Create unique key: corruption_type_idx (e.g., gaussian_noise_0, gaussian_noise_1, gaussian_noise_2)
            corruption_key = f"{corruption_type}_{idx}"
            corruption_params[corruption_key] = c_param
            corruption_metrics[corruption_key] = get_metrics_collection(stochastic=stochastic, num_classes=num_classes, n_bins=n_bins, device=device)
            
            # Initialize calibration data for this corruption if needed
            if calibration_curve:
                corruption_calibration_data[corruption_key] = {
                    "confidences": [],
                    "accuracies": [],
                    "bin_edges": torch.linspace(0, 1, n_bins + 1)
                }

    total_batches = len(data_loader)
    iterate = tqdm(data_loader, total=total_batches, desc="Eval (clean+corruptions)", leave=True)

    is_mcdropout = hasattr(model, 'is_mc_dropout') and model.is_mc_dropout
    # Loop through validation data
    for batch_idx, batch in enumerate(iterate):
        x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        probs = F.softmax(logits, dim=1)

        # Per-sample metrics
        loss_val = criterion(logits, y)  # expects: reduction='mean'
        max_conf = probs.max(dim=1).values                    # (B,)
        energy = torch.logsumexp(logits, dim=1)               # (B,)

        # Update clean metrics
        metrics_clean["loss"].update(loss_val)
        metrics_clean["accuracy"].update(logits, y)
        metrics_clean["ece"].update(probs, y)
        metrics_clean["confidence"].update(max_conf)
        metrics_clean["energy"].update(energy)

        # Calculate entropy for deterministic or stochastic models
        if stochastic:
            # Predictive entropy, mutual information for stochastic models
            predictive_entropy, mutual_information = model.get_entropies(x)
            metrics_clean["predictive_entropy"].update(predictive_entropy)
            metrics_clean["mutual_information"].update(mutual_information)
        else:
            entropy = (-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=1))  # (B,)
            metrics_clean["entropy"].update(entropy)


        # Collect calibration data for clean split (if needed)
        if calibration_curve:
            preds_clean = logits.argmax(dim=1)
            is_correct_clean = (preds_clean == y).float().cpu()
            calibration_data_clean["confidences"].append(max_conf.cpu())
            calibration_data_clean["accuracies"].append(is_correct_clean)

        # Corrupted versions
        if corruptor is not None:
            x_corr = corruptor(x, y)  # Returns (B, N_corr, C, H, W)

            for j, (corruption, params) in enumerate(corruption_list):
                # Create unique key matching initialization
                corruption_key = f"{corruption}_{j}"
                # Extract the j-th corruption from the stacked tensor
                # x_corr[:, j, ...] gives (B, C, H, W)
                x_j = x_corr[:, j, :, :, :].to(device)  # Explicit shape to avoid issues

                logits_j = model(x_j)
                probs_j = F.softmax(logits_j, dim=1)

                loss_j = criterion(logits_j, y)
                max_conf_j = probs_j.max(dim=1).values
                energy_j = torch.logsumexp(logits_j, dim=1)

                # get dictionary for this corruption
                m = corruption_metrics[corruption_key]
                # update metrics
                m["loss"].update(loss_j)
                m["accuracy"].update(logits_j, y)
                m["ece"].update(probs_j, y)
                m["confidence"].update(max_conf_j)
                m["energy"].update(energy_j)

                # Calculate entropy for deterministic or stochastic models
                if stochastic:
                    # Predictive entropy, mutual information for stochastic models
                    predictive_entropy, mutual_information = model.get_entropies(x_j)
                    m["predictive_entropy"].update(predictive_entropy)
                    m["mutual_information"].update(mutual_information)
                else:
                    entropy_j = (-(probs_j.clamp_min(1e-12) * probs_j.clamp_min(1e-12).log()).sum(dim=1))
                    m["entropy"].update(entropy_j)

                # Collect calibration data for this corruption (if needed)
                if calibration_curve:
                    preds_j = logits_j.argmax(dim=1)
                    is_correct_j = (preds_j == y).float().cpu()
                    corruption_calibration_data[corruption_key]["confidences"].append(max_conf_j.cpu())
                    corruption_calibration_data[corruption_key]["accuracies"].append(is_correct_j)

    # Compute final metrics
    results = {}
    clean_res = metrics_clean.compute()
    results["normal"] = {k: _to_native(v) for k, v in clean_res.items()}

    # Add calibration data for clean split if requested
    if calibration_curve:
        results["normal"]["calibration"] = _compute_calibration_curve(
            calibration_data_clean["confidences"],
            calibration_data_clean["accuracies"],
            calibration_data_clean["bin_edges"]
        )

    if corruptor is not None:
        results["corruption"] = {}
        
        for name, m in corruption_metrics.items():
            res = m.compute()
            results["corruption"][name] = {"params": corruption_params[name], "metrics": {k: _to_native(v) for k, v in res.items()}}
            
            # Add calibration data for this corruption if requested
            if calibration_curve:
                results["corruption"][name]["calibration"] = _compute_calibration_curve(
                    corruption_calibration_data[name]["confidences"],
                    corruption_calibration_data[name]["accuracies"],
                    corruption_calibration_data[name]["bin_edges"]
                )

    return results

# -----------------------



def save_results_to_dataframe(results: dict, filename: str, results_dir: str = "validation_results"):
    """
    Convert results dict from evaluation_pipeline() into a pandas DataFrame
    using MultiIndex rows and save it under <results_dir>/<filename>.csv.

    The MultiIndex has levels:
      - split ("normal" or "corruption")
      - name  (corruption name or "clean")
      - key   (metric name or parameter key)
    """

    rows = []

    # --------------------- CLEAN ---------------------
    normal_metrics = results.get("normal", {})
    for key, value in normal_metrics.items():
        rows.append(("normal", "clean", key, value))

    # ------------------- CORRUPTIONS ----------------------------
    corruptions = results.get("corruption", {})

    for cname, entry in corruptions.items():
        params = entry.get("params", {})
        metrics = entry.get("metrics", {})

        # parameters
        if isinstance(params, dict):
            for pkey, pval in params.items():
                rows.append(("corruption", cname, f"param_{pkey}", pval))
        else:
            # if params is None or not a dict
            rows.append(("corruption", cname, "params", params))

        # metrics
        for mkey, mval in metrics.items():
            rows.append(("corruption", cname, mkey, mval))

    # ------------------- BUILD DATAFRAME ------------------------
    df = pd.DataFrame(rows, columns=["split", "name", "key", "value"])
    df.set_index(["split", "name", "key"], inplace=True)

    # ------------------- SAVE ----------------------------------
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, filename)

    # save as CSV by default
    if not save_path.endswith(".csv"):
        save_path += ".csv"

    df.to_csv(save_path)

    return df, save_path


def save_multiple_results_to_csv(results_dict_list, model_names_list, filename: str, results_dir: str = "validation_results"):
    """
    Combine multiple results dictionaries from evaluation_pipeline() into a single CSV.
    Handles models with different uncertainty metrics (entropy vs predictive_entropy + mutual_information).
    
    Args:
        results_dict_list: list of result dicts from evaluation_pipeline()
        model_names_list: list of model names (e.g., ["ResNet18", "ResNet18_Cal", "Ensemble", "MCDropout"])
        filename: str, output CSV filename (without .csv extension)
        results_dir: str, directory to save the CSV
    
    Returns:
        df: pandas DataFrame with MultiIndex (split, corruption, model, metric)
        save_path: path where CSV was saved
    """
    rows = []
    
    for model_idx, (results, model_name) in enumerate(zip(results_dict_list, model_names_list)):
        # --------------------- CLEAN ---------------------
        normal_metrics = results.get("normal", {})
        for key, value in normal_metrics.items():
            # Skip calibration data, only save metrics
            if key != "calibration":
                rows.append(("normal", "clean", model_name, key, value))
        
        # ------------------- CORRUPTIONS ----------------------------
        corruptions = results.get("corruption", {})
        
        for cname, entry in corruptions.items():
            metrics = entry.get("metrics", {})
            
            # metrics
            for mkey, mval in metrics.items():
                # Skip calibration data, only save metrics
                if mkey != "calibration":
                    rows.append(("corruption", cname, model_name, mkey, mval))
    
    # ------------------- BUILD DATAFRAME ------------------------
    df = pd.DataFrame(rows, columns=["split", "corruption", "model", "metric", "value"])
    df.set_index(["split", "corruption", "model", "metric"], inplace=True)
    
    # ------------------- SAVE ----------------------------------
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, filename)
    
    # save as CSV by default
    if not save_path.endswith(".csv"):
        save_path += ".csv"
    
    df.to_csv(save_path)
    
    return df, save_path



# ------------------------- Plot comparison of four models -------------------------


def compare_four_models(model_name='resnet18', aug=False, mixup=False, corr_num=None, dataset="CIFAR10"):
    """
    Compare four uncertainty quantification approaches on the same dataset and training configuration:
    1. Baseline (uncalibrated ResNet18)
    2. Temperature Scaled (calibrated ResNet18)
    3. Deep Ensemble (5 models)
    4. MC Dropout
    
    All models use the same underlying ResNet18 architecture and are trained on the same dataset
    with the same augmentation, mixup, and corruption settings.
    
    Args:
        model_name: str, model architecture ('resnet18', 'densenet121', 'vit-small')
        aug: bool, whether models were trained with data augmentation
        mixup: bool, whether models were trained with mixup
        corr_num: int or None, corruption number used in training
        dataset: str, dataset name (default: 'CIFAR10')
    
    Returns:
        results_dict: dict with keys 'base', 'calibrated', 'ensemble', 'mcdropout' containing evaluation results
        csv_path: path to saved comparison CSV
        plot_path: path to saved calibration curve plot
    """
    from models import get_trained_model, MCDropoutModel
    from engine import get_dataloaders, get_eval_corruptor
    from pathlib import Path

    print(f"\n{'='*70}")
    print(f"Comparing 4 models: {model_name.upper()}")
    print(f"  Augmentation: {aug}, Mixup: {mixup}, Corruption: {corr_num}")
    print(f"{'='*70}")

    # --------------------- Setup dataloaders and criterion ---------------------
    print(f"\nLoading dataloaders...")
    train_loader, val_loader, test_loader, mean, std, norm_fn, denorm_fn = get_dataloaders(
        dataset, batch_size=128, augment=False
    )
    criterion = torch.nn.CrossEntropyLoss()
    print(f"✓ Test set loaded")

    # --------------------- Load all four models ---------------------
    print(f"\nLoading models...")
    
    # Baseline (uncalibrated)
    model_base, path_base = get_trained_model(
        model_name=model_name, 
        aug=aug, 
        mixup=mixup, 
        corr_num=corr_num, 
        calibrated=False, 
        dataset=dataset,
        num_classes=10
    )
    print(f"✓ Baseline model loaded")
    
    # Calibrated
    model_cal, path_cal = get_trained_model(
        model_name=model_name, 
        aug=aug, 
        mixup=mixup, 
        corr_num=corr_num, 
        calibrated=True, 
        dataset=dataset,
        num_classes=10
    )
    print(f"✓ Calibrated model loaded")
    
    # MC Dropout (wrapped version of baseline)
    model_mcdropout = MCDropoutModel(model_base)
    print(f"✓ MC Dropout model created")
    
    # Deep Ensemble (load from checkpoint)
    # Build model_string with same config as other models
    ensemble_suffix = ""
    if corr_num:
        ensemble_suffix += f"_corr{corr_num}"
    if aug:
        ensemble_suffix += "_aug"
    if mixup:
        ensemble_suffix += "_mixup"
    
    # For baseline ensemble (no aug, no mixup, no corruption), use simple "ensemble5.pth"
    if not aug and not mixup and corr_num is None:
        ensemble_model_string = "ensemble5"
    else:
        ensemble_model_string = f"ensemble5{ensemble_suffix}" if ensemble_suffix else "ensemble5_baseline"
    
    model_ens, path_ens = get_trained_model(
        model_string=ensemble_model_string,
        dataset=dataset,
        num_classes=10
    )
    print(f"✓ Deep Ensemble model loaded")
    
    # Extract model name for saving
    path = Path(path_base)
    model_name_str = path.stem

    # --------------------- Create single corruptor object ---------------------
    print(f"\nInitializing image corruptor...")
    corruptor = get_eval_corruptor(
        model=model_base,  # Use base model initially (will be updated per model)
        mean=mean,
        std=std,
        normalize_fn=norm_fn,
        denormalize_fn=denorm_fn
    )
    print(f"✓ Corruptor initialized")

    # --------------------- Evaluate all four models ---------------------
    print(f"\nEvaluating models on test set with corruptions...")
    
    results_dict = {}
    
    # Baseline
    print(f"\n  1. Baseline (uncalibrated)...")
    corruptor.model = model_base
    results_dict['base'] = evaluation_pipeline(
        model=model_base,
        data_loader=test_loader,
        criterion=criterion,
        num_classes=10,
        corruptor=corruptor,
        calibration_curve=True,
        stochastic=False
    )
    print(f"     ✓ Complete")
    
    # Calibrated
    print(f"  2. Temperature Scaled (calibrated)...")
    corruptor.model = model_cal
    results_dict['calibrated'] = evaluation_pipeline(
        model=model_cal,
        data_loader=test_loader,
        criterion=criterion,
        num_classes=10,
        corruptor=corruptor,
        calibration_curve=True,
        stochastic=False
    )
    print(f"     ✓ Complete")
    
    # MC Dropout
    print(f"  3. MC Dropout...")
    corruptor.model = model_base  # Use base model for adversarial attacks in corruptor
    results_dict['mcdropout'] = evaluation_pipeline(
        model=model_mcdropout,
        data_loader=test_loader,
        criterion=criterion,
        num_classes=10,
        corruptor=corruptor,
        calibration_curve=True,
        stochastic=True
    )
    print(f"     ✓ Complete")
    
    # Deep Ensemble
    print(f"  4. Deep Ensemble...")
    corruptor.model = model_ens
    results_dict['ensemble'] = evaluation_pipeline(
        model=model_ens,
        data_loader=test_loader,
        criterion=criterion,
        num_classes=10,
        corruptor=corruptor,
        calibration_curve=True,
        stochastic=True
    )
    print(f"     ✓ Complete")

    # --------------------- Save results as CSV -----------------
    print(f"\nSaving results to CSV...")
    results_list = [
        results_dict['base'], 
        results_dict['calibrated'], 
        results_dict['ensemble'], 
        results_dict['mcdropout']
    ]
    model_names_list = ["Baseline", "Calibrated", "Ensemble", "MC_Dropout"]
    
    os.makedirs("validation_results", exist_ok=True)
    df, csv_path = save_multiple_results_to_csv(
        results_list, 
        model_names_list, 
        filename=f"{model_name_str}_comparison",
        results_dir="validation_results"
    )
    print(f"✓ Results saved to: {csv_path}")

    # --------------------- Create and save plot -----------------
    print(f"\nGenerating calibration curves plot...")
    
    # Build plot title
    config_str = f"{model_name.upper()}"
    if aug or mixup or corr_num:
        config_parts = []
        if aug:
            config_parts.append("Aug")
        if mixup:
            config_parts.append("Mixup")
        if corr_num:
            config_parts.append(f"Corr{corr_num}")
        config_str += f" - {', '.join(config_parts)}"
    
    fig, axes = plot_calibration_curves_comparison_four_models(
        results_dict['base'],
        results_dict['calibrated'],
        results_dict['ensemble'],
        results_dict['mcdropout'],
        model_name=config_str
    )
    
    save_dir = "./validation_results/comparison_plots"
    os.makedirs(save_dir, exist_ok=True)
    plot_path = os.path.join(save_dir, f"{model_name_str}_comparison.png")
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to: {plot_path}")
    
    plt.show()
    
    print(f"\n{'='*70}")
    print(f"Comparison complete!")
    print(f"  CSV: {csv_path}")
    print(f"  Plot: {plot_path}")
    print(f"{'='*70}\n")
    
    return results_dict, csv_path, plot_path