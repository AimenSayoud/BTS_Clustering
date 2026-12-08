# src/utils/export_utils.py

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
import os
import logging
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

logger = logging.getLogger(__name__)

def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

def export_kmeans_insights(df: pd.DataFrame, 
                          cluster_col: str, 
                          feature_cols: List[str],
                          model_details: Dict,
                          output_path: str) -> Dict:
    """
    Export K-means clustering insights to JSON format.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing cluster assignments
    cluster_col : str
        Column name with cluster assignments
    feature_cols : List[str]
        List of feature columns used for clustering
    model_details : Dict
        Dictionary with clustering results from KMeansClusterer
    output_path : str
        Path to save the JSON file
        
    Returns
    -------
    Dict
        Dictionary of exported insights
    """
    # Calculate cluster statistics
    clusters = sorted(df[cluster_col].unique())
    cluster_details = {}
    
    for cluster_id in clusters:
        cluster_df = df[df[cluster_col] == cluster_id]
        
        # Basic statistics
        stats = {
            "size": len(cluster_df),
            "percentage": round(len(cluster_df) / len(df) * 100, 2),
            "characteristics": {}
        }
        
        # Add mean values for features
        for col in feature_cols:
            stats["characteristics"][col] = round(float(cluster_df[col].mean()), 4)
        
        # Add additional statistics if available
        if "cluster_stats" in model_details and cluster_id in model_details["cluster_stats"]:
            cluster_stats = model_details["cluster_stats"][cluster_id]
            if "mean_values" not in stats:
                stats["mean_values"] = {}
            
            # Add any additional metrics from model details
            for k, v in cluster_stats.items():
                if k not in ["count", "percentage"] and not k.startswith("mean_"):
                    stats[k] = v
        
        cluster_details[int(cluster_id)] = stats
    
    # Combine all insights
    kmeans_insights = {
        "algorithm": "K-means",
        "feature_type": cluster_col.split('_')[0],  # Extract type from column name
        "n_clusters": len(clusters),
        "evaluation_metrics": model_details.get("evaluation", {}),
        "cluster_details": cluster_details
    }
    
    # Convert numpy types and save
    serializable_insights = convert_numpy_types(kmeans_insights)
    with open(output_path, 'w') as f:
        json.dump(serializable_insights, f, indent=4)
    
    logger.info(f"Exported K-means insights to {output_path}")
    return serializable_insights

def export_hierarchical_insights(df: pd.DataFrame, 
                                cluster_col: str, 
                                feature_cols: List[str],
                                model_details: Dict,
                                output_path: str) -> Dict:
    """Export hierarchical clustering insights to JSON format."""
    
    # Calculate cluster statistics
    clusters = sorted(df[cluster_col].unique())
    cluster_details = {}
    
    for cluster_id in clusters:
        cluster_df = df[df[cluster_col] == cluster_id]
        
        # Basic statistics
        stats = {
            "size": len(cluster_df),
            "percentage": round(len(cluster_df) / len(df) * 100, 2),
            "characteristics": {}
        }
        
        # Add mean values for features
        for col in feature_cols:
            if col in cluster_df.columns:
                stats["characteristics"][col] = round(float(cluster_df[col].mean()), 4)
        
        cluster_details[int(cluster_id)] = stats
    
    # Extract parameters
    linkage_method = model_details.get("method", "ward")
    evaluation_metrics = model_details.get("evaluation", {})
    
    # Prepare linkage matrix if available (sample only for JSON serialization)
    linkage_matrix = None
    if "linkage_matrix" in model_details:
        # Take only first 10 rows of linkage matrix for JSON export
        linkage_data = model_details["linkage_matrix"]
        if hasattr(linkage_data, 'tolist'):
            linkage_matrix = linkage_data[:10].tolist()
    
    # Combine all insights
    hierarchical_insights = {
        "algorithm": "Hierarchical",
        "feature_type": cluster_col.split('_')[0],  # Extract type from column name
        "n_clusters": len(clusters),
        "parameters": {
            "method": linkage_method,
            "max_samples": model_details.get("max_samples", None),
            "standardize": model_details.get("standardize", True),
        },
        "evaluation_metrics": evaluation_metrics,
        "cluster_details": cluster_details,
        "linkage_matrix_sample": linkage_matrix,  # Include sample of linkage matrix if available
    }
    
    # Convert numpy types and save
    serializable_insights = convert_numpy_types(hierarchical_insights)
    with open(output_path, 'w') as f:
        json.dump(serializable_insights, f, indent=4)
    
    logger.info(f"Exported Hierarchical clustering insights to {output_path}")
    return serializable_insights

def export_site_level_assignments(df: pd.DataFrame,
                                 id_cols: List[str],
                                 metric_cols: List[str],
                                 cluster_cols: List[str],
                                 cluster_descriptions: Dict[str, Dict[int, str]],
                                 output_path: str) -> None:
    """
    Export site-level cluster assignments with key metrics.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with cluster assignments
    id_cols : List[str]
        Columns identifying sites (e.g., Site_ID, Cell_Name)
    metric_cols : List[str]
        Key performance metrics to include
    cluster_cols : List[str]
        Columns containing cluster assignments
    cluster_descriptions : Dict[str, Dict[int, str]]
        Nested dictionary mapping cluster columns and IDs to descriptions
    output_path : str
        Path to save the CSV file
    """
    # Select columns for the report
    report_cols = id_cols + metric_cols + cluster_cols
    site_report = df[report_cols].copy()
    
    # Add descriptive columns for each clustering approach
    for cluster_col, descriptions in cluster_descriptions.items():
        if cluster_col in df.columns:
            desc_col = f"{cluster_col}_description"
            site_report[desc_col] = site_report[cluster_col].map(descriptions)
    
    # Save to CSV
    site_report.to_csv(output_path, index=False)
    logger.info(f"Exported site-level cluster assignments to {output_path}")

# === VISUALIZATION DATA EXPORT FUNCTIONS ===

def export_cluster_profiles_data(df: pd.DataFrame, 
                                cluster_column: str, 
                                kpi_columns: List[str],
                                output_path: str,
                                normalized: bool = True) -> None:
    """
    Export cluster profile data to CSV and JSON files for frontend visualization.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with cluster assignments
    cluster_column : str
        Column containing cluster labels
    kpi_columns : List[str]
        KPI columns to include in profiles
    output_path : str
        Base path for output files (without extension)
    normalized : bool, optional
        Whether to export normalized data, by default True
    """
    # Calculate mean KPI values for each cluster
    cluster_means = df.groupby(cluster_column)[kpi_columns].mean()
    
    # Sort cluster labels if they are numeric
    try:
        if cluster_means.index.dtype == 'int64':
            # Special handling for noise cluster (-1)
            if -1 in cluster_means.index:
                # Put noise cluster first, then sort others
                noise_row = cluster_means.loc[[-1]]
                other_rows = cluster_means.loc[cluster_means.index != -1].sort_index()
                cluster_means = pd.concat([noise_row, other_rows])
            else:
                cluster_means = cluster_means.sort_index()
    except:
        # If sorting fails, keep original order
        pass
    
    # If normalized, scale values to 0-1 range
    if normalized:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = pd.DataFrame(
            scaler.fit_transform(cluster_means),
            index=cluster_means.index,
            columns=cluster_means.columns
        )
        # Rename noise cluster if present
        if -1 in normalized_data.index:
            normalized_data = normalized_data.rename(index={-1: 'Noise'})
        
        # Export normalized data
        norm_suffix = "_normalized" if normalized else "_absolute"
        normalized_data.to_csv(f"{output_path}{norm_suffix}.csv")
        
        # Also export as JSON for easy frontend consumption
        json_data = {
            "clusters": normalized_data.index.astype(str).tolist(),
            "features": normalized_data.columns.tolist(),
            "values": normalized_data.values.tolist(),
            "normalized": True
        }
        with open(f"{output_path}{norm_suffix}.json", 'w') as f:
            json.dump(convert_numpy_types(json_data), f, indent=2)
    
    # Always export absolute values
    # Rename noise cluster if present
    if -1 in cluster_means.index:
        cluster_means = cluster_means.rename(index={-1: 'Noise'})
    
    # Export absolute data
    cluster_means.to_csv(f"{output_path}_absolute.csv")
    
    # Also export as JSON for easy frontend consumption
    json_data = {
        "clusters": cluster_means.index.astype(str).tolist(),
        "features": cluster_means.columns.tolist(),
        "values": cluster_means.values.tolist(),
        "normalized": False
    }
    with open(f"{output_path}_absolute.json", 'w') as f:
        json.dump(convert_numpy_types(json_data), f, indent=2)
    
    logger.info(f"Exported cluster profile data to {output_path}")

def export_dimensionality_reduction_data(df: pd.DataFrame, 
                                        feature_columns: List[str],
                                        cluster_column: str,
                                        output_path: str,
                                        method: str = 'pca',
                                        standardize: bool = True,
                                        n_components: int = 2,
                                        tsne_perplexity: int = 30,
                                        tsne_iterations: int = 1000,
                                        tsne_learning_rate: Union[str, float] = 'auto') -> None:
    """
    Export dimensionality reduction data for frontend visualization.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with features and cluster assignments
    feature_columns : List[str]
        Columns used for dimensionality reduction
    cluster_column : str
        Column containing cluster labels
    output_path : str
        Base path for output files (without extension)
    method : str, optional
        Dimensionality reduction method ('pca' or 'tsne'), by default 'pca'
    standardize : bool, optional
        Whether to standardize features, by default True
    n_components : int, optional
        Number of components for reduction, by default 2
    tsne_perplexity : int, optional
        Perplexity parameter for t-SNE, by default 30
    tsne_iterations : int, optional
        Maximum iterations for t-SNE, by default 1000
    tsne_learning_rate : Union[str, float], optional
        Learning rate for t-SNE, by default 'auto'
    """
    from sklearn.preprocessing import StandardScaler
    import time
    
    # Extract feature values
    X = df[feature_columns].values
    
    # Standardize features if requested
    if standardize:
        X = StandardScaler().fit_transform(X)
    
    # Apply selected dimensionality reduction method
    method = method.lower()
    start_time = time.time()
    
    if method == 'tsne':
        # Apply t-SNE
        logger.info(f"Applying t-SNE with perplexity={tsne_perplexity}, iterations={tsne_iterations}")
        
        # Convert learning rate to numeric if 'auto'
        if tsne_learning_rate == 'auto':
            # Auto learning rate based on dataset size (N/12 is a common heuristic)
            tsne_learning_rate = max(200.0, len(X) / 12)
            logger.info(f"Using auto learning rate for t-SNE: {tsne_learning_rate}")
        
        # FIXED: Using n_iter for older scikit-learn versions
        tsne = TSNE(
            n_components=n_components,
            perplexity=min(tsne_perplexity, len(X) - 1),  # Ensure perplexity < n_samples
            n_iter=tsne_iterations,  # FIXED: Using n_iter for older scikit-learn
            learning_rate=tsne_learning_rate,
            random_state=42
        )
        X_reduced = tsne.fit_transform(X)
        
        # t-SNE doesn't provide variance explained
        var_explained = None
        method_name = "tsne"
    else:
        # Default to PCA
        logger.info(f"Applying PCA with n_components={n_components}")
        pca = PCA(n_components=n_components)
        X_reduced = pca.fit_transform(X)
        
        # Get variance explained for PCA
        var_explained = pca.explained_variance_ratio_
        method_name = "pca"
    
    # Log execution time
    execution_time = time.time() - start_time
    logger.info(f"{method_name.upper()} completed in {execution_time:.2f} seconds")
    
    # Get cluster labels
    labels = df[cluster_column].values
    
    # Create output DataFrame
    result_df = pd.DataFrame({
        'component_1': X_reduced[:, 0],
        'component_2': X_reduced[:, 1] if n_components > 1 else 0,
        'component_3': X_reduced[:, 2] if n_components > 2 else 0,
        'cluster': labels
    })
    
    # Add site identifier columns if available
    for id_col in ['Site_ID', 'Cell_Name', 'eNodeB_Name']:
        if id_col in df.columns:
            result_df[id_col] = df[id_col].values
    
    # Save to CSV
    result_df.to_csv(f"{output_path}_{method_name}.csv", index=False)
    
    # Create JSON for frontend
    unique_clusters = sorted(df[cluster_column].unique())
    
    # Prepare data for each cluster
    cluster_data = []
    for cluster_id in unique_clusters:
        cluster_mask = labels == cluster_id
        cluster_points = {
            "cluster_id": str(cluster_id),  # Convert to string for JSON
            "points": [
                {
                    "component_1": float(X_reduced[i, 0]),
                    "component_2": float(X_reduced[i, 1]) if n_components > 1 else 0.0,
                    "component_3": float(X_reduced[i, 2]) if n_components > 2 else 0.0,
                    "site_id": df.iloc[i]['Site_ID'] if 'Site_ID' in df.columns else f"site_{i}"
                }
                for i in range(len(X_reduced)) if cluster_mask[i]
            ]
        }
        cluster_data.append(cluster_points)
    
    # Create JSON structure
    json_data = {
        "method": method_name,
        "n_components": n_components,
        "variance_explained": var_explained.tolist() if var_explained is not None else None,
        "clusters": cluster_data,
        "parameters": {
            "standardized": standardize,
            "perplexity": tsne_perplexity if method == 'tsne' else None,
            "learning_rate": float(tsne_learning_rate) if method == 'tsne' else None,
            "iterations": tsne_iterations if method == 'tsne' else None
        },
        "total_points": len(X_reduced),
        "execution_time_seconds": execution_time
    }
    
    # Save JSON
    with open(f"{output_path}_{method_name}.json", 'w') as f:
        json.dump(convert_numpy_types(json_data), f, indent=2)
    
    logger.info(f"Exported {method_name.upper()} dimensionality reduction data to {output_path}_{method_name}.csv and .json")

def export_cluster_distribution_data(df: pd.DataFrame, 
                                    cluster_columns: List[str],
                                    output_path: str) -> None:
    """
    Export cluster distribution data for frontend visualization.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with cluster assignments
    cluster_columns : List[str]
        Columns containing cluster assignments
    output_path : str
        Base path for output files (without extension)
    """
    # Create distribution data for each clustering method
    distributions = {}
    
    for col in cluster_columns:
        if col in df.columns:
            # Count number of sites in each cluster
            cluster_counts = df[col].value_counts().sort_index()
            
            # Handle noise points (-1) specially
            if -1 in cluster_counts.index:
                # Rename noise cluster for better readability
                cluster_counts = cluster_counts.rename({-1: 'Noise'})
            
            # Calculate percentages
            total = cluster_counts.sum()
            percentages = (cluster_counts / total * 100).round(2)
            
            # Create combined data
            distribution_data = pd.DataFrame({
                'count': cluster_counts,
                'percentage': percentages
            })
            
            # Add to distributions dictionary
            distributions[col] = distribution_data
            
            # Save individual distribution to CSV
            distribution_data.to_csv(f"{output_path}_{col}.csv")
    
    # Create JSON structure for frontend
    json_data = {}
    for col, data in distributions.items():
        json_data[col] = {
            "clusters": [str(c) for c in data.index.tolist()],
            "counts": data['count'].tolist(),
            "percentages": data['percentage'].tolist()
        }
    
    # Save combined JSON
    with open(f"{output_path}_all.json", 'w') as f:
        json.dump(convert_numpy_types(json_data), f, indent=2)
    
    logger.info(f"Exported cluster distribution data to {output_path}")

def export_hierarchical_dendrogram_data(linkage_matrix: np.ndarray,
                                       labels: Optional[List[str]],
                                       output_path: str,
                                       max_samples: int = 100) -> None:
    """
    Export hierarchical clustering dendrogram data for frontend visualization.
    
    Parameters
    ----------
    linkage_matrix : np.ndarray
        Linkage matrix from hierarchical clustering
    labels : Optional[List[str]]
        Labels for the samples
    output_path : str
        Path to save the JSON file
    max_samples : int, optional
        Maximum number of samples to include for visualization, by default 100
    """
    # Truncate data if too large for visualization
    if len(linkage_matrix) > max_samples:
        logger.info(f"Truncating dendrogram data to {max_samples} samples for visualization")
        # Use first max_samples rows
        truncated_matrix = linkage_matrix[:max_samples]
        truncated_labels = labels[:max_samples] if labels else None
    else:
        truncated_matrix = linkage_matrix
        truncated_labels = labels
    
    # Create JSON structure
    json_data = {
        "linkage_matrix": convert_numpy_types(truncated_matrix),
        "labels": truncated_labels,
        "n_original_samples": len(linkage_matrix),
        "n_exported_samples": len(truncated_matrix),
        "truncated": len(linkage_matrix) > max_samples
    }
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    logger.info(f"Exported hierarchical dendrogram data to {output_path}")

def export_algorithm_parameter_search(results: Dict, 
                                     algorithm: str,
                                     output_path: str) -> None:
    """
    Export algorithm parameter search results for frontend visualization.
    
    This function exports the results of parameter search (optimal k, silhouette scores, etc.)
    for clustering algorithms in a standardized format.
    
    Parameters
    ----------
    results : Dict
        Dictionary of parameter search results from the clustering algorithm
    algorithm : str
        Algorithm name ('kmeans', 'hierarchical')
    output_path : str
        Base path for output files (without extension)
    """
    # Initialize the structure based on the unified format
    export_data = {
        "algorithm": algorithm,
        "parameters": {},
        "metrics": {},
        "best_parameters": {}
    }
    
    # Fill in algorithm-specific data
    if algorithm == 'kmeans':
        # KMeans parameters
        export_data["parameters"]["k_values"] = results.get("k", [])
        
        # KMeans metrics
        export_data["metrics"]["inertia"] = results.get("inertia", [])
        export_data["metrics"]["silhouette"] = results.get("silhouette", [])
        
        # Ensure convergence data is included if available
        if "convergence" in results:
            export_data["metrics"]["convergence"] = results.get("convergence", [])
        else:
            # If no convergence data is provided, set all as True (assumed converged)
            export_data["metrics"]["convergence"] = [True] * len(export_data["parameters"]["k_values"])
        
        # Best parameters
        export_data["best_parameters"]["k"] = results.get("recommended_k")
        if "silhouette" in results and results["silhouette"]:
            best_idx = results["k"].index(results["recommended_k"]) if results["recommended_k"] in results["k"] else -1
            if best_idx >= 0 and best_idx < len(results["silhouette"]):
                export_data["best_parameters"]["silhouette_score"] = results["silhouette"][best_idx]
    
    elif algorithm == 'hierarchical':
        # Hierarchical parameters
        if "all_results" in results:
            all_results = results["all_results"]
            n_clusters_list = [r["n_clusters"] for r in all_results]
            methods_list = [r["method"] for r in all_results]
            silhouette_list = [r["silhouette"] for r in all_results]
            
            export_data["parameters"]["n_clusters_values"] = n_clusters_list
            export_data["parameters"]["methods"] = methods_list
            export_data["metrics"]["silhouette"] = silhouette_list
        
        # Best parameters
        if "best_params" in results:
            export_data["best_parameters"] = results["best_params"]
            export_data["best_parameters"]["silhouette_score"] = results.get("best_silhouette", None)
    
    # Convert numpy types
    export_data = convert_numpy_types(export_data)
    
    # Save to JSON
    with open(f"{output_path}.json", 'w') as f:
        json.dump(export_data, f, indent=2)
    
    logger.info(f"Exported {algorithm} parameter search results to {output_path}.json")

def export_spatial_analysis_data(spatial_data: Dict, output_path: str) -> None:
    """Export spatial analysis data for frontend visualization."""
    
    # Convert numpy types for JSON serialization
    serializable_data = convert_numpy_types(spatial_data)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(serializable_data, f, indent=2)
    
    logger.info(f"Exported spatial analysis data to {output_path}")

def export_cluster_centroids(centroids: np.ndarray, 
                           feature_names: List[str],
                           output_path: str) -> None:
    """Export cluster centroids for analysis and visualization."""
    
    # Create DataFrame
    centroids_df = pd.DataFrame(
        centroids, 
        columns=feature_names,
        index=[f"Cluster_{i}" for i in range(len(centroids))]
    )
    
    # Save to CSV
    centroids_df.to_csv(f"{output_path}.csv")
    
    # Create JSON structure
    json_data = {
        "centroids": convert_numpy_types(centroids),
        "feature_names": feature_names,
        "n_clusters": len(centroids),
        "n_features": len(feature_names)
    }
    
    # Save to JSON
    with open(f"{output_path}.json", 'w') as f:
        json.dump(json_data, f, indent=2)
    
    logger.info(f"Exported cluster centroids to {output_path}")