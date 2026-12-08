import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from typing import List, Dict, Tuple, Any
import logging

logger = logging.getLogger(__name__)

def internal_validation(df: pd.DataFrame, features: List[str], labels: np.ndarray) -> Dict[str, float]:
    """
    Calculate internal validation metrics for clustering.
    
    Internal validation metrics assess cluster quality based only on the data and clustering
    results themselves, without external reference labels. These metrics measure two key aspects:
    
    1. Cohesion: How similar objects within the same cluster are (compactness)
    2. Separation: How different objects in different clusters are (distinctness)
    
    This function calculates three widely used metrics:
    - Silhouette Score: Measures both cohesion and separation (-1 to 1, higher is better)
    - Davies-Bouldin Index: Measures the average similarity ratio of each cluster with its 
      most similar cluster (lower is better)
    - Calinski-Harabasz Index: Ratio of between-cluster variance to within-cluster variance
      (higher is better)
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data containing features used for clustering
    features : List[str]
        List of feature columns used for clustering
    labels : np.ndarray
        Cluster labels assigned by the clustering algorithm
        
    Returns
    -------
    Dict[str, float]
        Dictionary of internal validation metrics with their values
    """
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    
    X = df[features].values
    
    # Skip if only one cluster or all points are noise
    # Most internal validation metrics require at least two distinct clusters
    unique_labels = set(labels)
    if len(unique_labels) <= 1 or (len(unique_labels) == 2 and -1 in unique_labels):
        return {
            'silhouette': None,
            'davies_bouldin': None,
            'calinski_harabasz': None
        }
    
    # Filter out noise points for metrics
    # DBSCAN marks noise points with -1, which should be excluded from validation
    # as they don't belong to any cluster and would distort the metrics
    if -1 in unique_labels:
        non_noise_mask = labels != -1
        X_filtered = X[non_noise_mask]
        labels_filtered = labels[non_noise_mask]
    else:
        X_filtered = X
        labels_filtered = labels
    
    # Calculate metrics if we have enough data
    # We need at least 2 points and 2 clusters for meaningful validation
    metrics = {}
    
    if len(X_filtered) > 1 and len(set(labels_filtered)) > 1:
        try:
            # Silhouette Score: Measures how similar an object is to its own cluster compared to other clusters
            # Range: [-1, 1], where higher values indicate better-defined clusters
            # A high score indicates that objects are well-matched to their clusters and poorly matched to others
            metrics['silhouette'] = silhouette_score(X_filtered, labels_filtered)
            
            # Davies-Bouldin Index: Average similarity ratio of each cluster with its most similar cluster
            # Lower values indicate better clustering (more distinct clusters)
            # It's based on the ratio of within-cluster distances to between-cluster distances
            metrics['davies_bouldin'] = davies_bouldin_score(X_filtered, labels_filtered)
            
            # Calinski-Harabasz Index: Ratio of between-cluster variance to within-cluster variance
            # Higher values indicate better-defined clusters
            # It rewards compact clusters that are well-separated from each other
            metrics['calinski_harabasz'] = calinski_harabasz_score(X_filtered, labels_filtered)
        except Exception as e:
            logger.error(f"Error calculating validation metrics: {e}")
            metrics = {
                'silhouette': None,
                'davies_bouldin': None,
                'calinski_harabasz': None
            }
    else:
        metrics = {
            'silhouette': None,
            'davies_bouldin': None,
            'calinski_harabasz': None
        }
    
    return metrics

def stability_validation(df: pd.DataFrame, features: List[str], 
                        algorithm_fn: callable, n_runs: int = 10, **params) -> Dict[str, float]:
    """
    Assess clustering stability by running multiple times.
    
    Clustering stability refers to the consistency of results when the algorithm is
    run multiple times with the same parameters but different random initializations
    or on slightly perturbed data. A stable clustering algorithm should produce
    similar results across multiple runs.
    
    This function:
    1. Runs the clustering algorithm multiple times (n_runs)
    2. Compares the similarity of the resulting cluster assignments using
       Adjusted Rand Index (ARI) and Adjusted Mutual Information (AMI)
    3. Summarizes the stability metrics (mean, min, max, standard deviation)
    
    ARI and AMI are preferred for comparing clusterings because they:
    - Are adjusted for chance (random clustering would score near 0)
    - Handle different numbers of clusters
    - Are symmetric (the order of comparison doesn't matter)
    - Account for different cluster sizes
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data containing features for clustering
    features : List[str]
        List of feature columns to use for clustering
    algorithm_fn : callable
        Function to run clustering algorithm with signature:
        func(df, features, **params) -> (df_with_labels, results_dict)
    n_runs : int, optional
        Number of runs to perform, by default 10
    **params : Any
        Additional parameters for algorithm function
        
    Returns
    -------
    Dict[str, float]
        Dictionary of stability metrics:
        - 'mean_ari': Mean Adjusted Rand Index between pairs of runs
        - 'min_ari': Minimum ARI (most dissimilar pair)
        - 'max_ari': Maximum ARI (most similar pair)
        - 'std_ari': Standard deviation of ARI
        - 'mean_ami': Mean Adjusted Mutual Information
    """
    all_labels = []
    
    # Run clustering multiple times
    for i in range(n_runs):
        logger.info(f"Stability validation run {i+1}/{n_runs}")
        
        try:
            # Run the clustering algorithm
            # The expected return format is (df_with_labels, results_dict)
            result_df, results = algorithm_fn(df, features, **params)
            
            # Extract labels from the result dataframe
            # We find the cluster column by identifying which column was added
            # during the clustering process (not in the original dataframe)
            cluster_column = [col for col in result_df.columns if col not in df.columns][0]
            labels = result_df[cluster_column].values
            
            all_labels.append(labels)
        except Exception as e:
            logger.error(f"Error in clustering run {i+1}: {e}")
            # Skip this run
    
    # Skip analysis if we don't have enough successful runs (need at least 2 to compare)
    if len(all_labels) < 2:
        logger.warning("Not enough successful runs for stability analysis")
        return {
            'mean_ari': None,
            'min_ari': None,
            'max_ari': None,
            'std_ari': None,
            'mean_ami': None
        }
    
    # Calculate pairwise ARI and AMI
    # For n runs, we need to calculate n(n-1)/2 pairwise comparisons
    n = len(all_labels)
    ari_matrix = np.zeros((n, n))
    ami_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i+1, n):
            # Adjusted Rand Index: Measures the similarity of two clusterings
            # Range: [-1, 1], where 1 means perfect agreement between clusterings
            # 0 means the agreement is no better than random chance
            ari = adjusted_rand_score(all_labels[i], all_labels[j])
            
            # Adjusted Mutual Information: Measures the information shared by two clusterings
            # Range: [0, 1], where 1 means perfect agreement
            # Similar to ARI but based on information theory
            ami = adjusted_mutual_info_score(all_labels[i], all_labels[j])
            
            # Store values symmetrically in the matrices
            ari_matrix[i, j] = ari
            ari_matrix[j, i] = ari
            
            ami_matrix[i, j] = ami
            ami_matrix[j, i] = ami
    
    # Extract upper triangular part (excluding diagonal)
    # This gives us all unique pairwise comparisons without duplicates
    upper_indices = np.triu_indices(n, k=1)
    ari_values = ari_matrix[upper_indices]
    ami_values = ami_matrix[upper_indices]
    
    # Analyze stability
    stability = {
        'mean_ari': np.mean(ari_values),   # Average agreement between runs
        'min_ari': np.min(ari_values),     # Worst-case agreement
        'max_ari': np.max(ari_values),     # Best-case agreement
        'std_ari': np.std(ari_values),     # Variability in agreement
        'mean_ami': np.mean(ami_values)    # Average information shared between runs
    }
    
    logger.info(f"Stability analysis results: mean ARI={stability['mean_ari']:.4f}, "
               f"std ARI={stability['std_ari']:.4f}")
    
    return stability

def compare_clustering_results(df: pd.DataFrame, cluster_columns: List[str]) -> Dict[str, Any]:
    """
    Compare results from different clustering algorithms.
    
    This function provides a comprehensive comparison of multiple clustering results
    on the same dataset. It calculates:
    
    1. Pairwise similarity scores (ARI and AMI) between different clustering results
    2. Cross-tabulations showing how points are distributed across clusters in different methods
    3. Cluster counts and noise point statistics for each clustering method
    
    Cross-tabulation is particularly useful for understanding how clusters from one method
    map to clusters from another method. For example, it reveals whether a cluster from
    method A is split across multiple clusters in method B, or if it maps cleanly to a
    single cluster.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments in multiple columns
    cluster_columns : List[str]
        List of columns containing cluster assignments from different methods
        
    Returns
    -------
    Dict[str, Any]
        Dictionary of comparison metrics and cross-tabulations:
        - 'pairwise_scores': Dictionary of ARI and AMI between pairs of clustering results
        - 'cross_tabs': Dictionary of cross-tabulation tables between pairs of clustering results
        - 'cluster_counts': Dictionary of cluster counts and noise point counts
    """
    results = {
        'pairwise_scores': {},
        'cross_tabs': {},
        'cluster_counts': {}
    }
    
    # Count number of clusters in each result
    # This helps us understand the granularity of each clustering method
    for col in cluster_columns:
        if col in df.columns:
            # Count unique values (excluding noise clusters)
            unique_values = set(df[col].values)
            if -1 in unique_values:
                unique_values.remove(-1)
            
            results['cluster_counts'][col] = len(unique_values)
            
            # Count noise points if present (in DBSCAN, noise points are labeled as -1)
            noise_count = (df[col] == -1).sum()
            results['cluster_counts'][f"{col}_noise"] = noise_count
    
    # Calculate pairwise scores
    # These quantify the similarity between different clustering results
    for i, col1 in enumerate(cluster_columns):
        for j, col2 in enumerate(cluster_columns):
            if i < j and col1 in df.columns and col2 in df.columns:
                # Get labels
                labels1 = df[col1].values
                labels2 = df[col2].values
                
                # Adjust for noise points if present in either clustering
                # Noise points (-1) are excluded from the comparison for more accurate similarity measures
                # since noise in one method doesn't necessarily correspond to noise in another
                mask = (labels1 != -1) & (labels2 != -1)
                if mask.any():
                    filtered_labels1 = labels1[mask]
                    filtered_labels2 = labels2[mask]
                    
                    # Calculate metrics if we have enough data
                    # We need at least 2 distinct clusters in each result for meaningful comparison
                    if len(set(filtered_labels1)) > 1 and len(set(filtered_labels2)) > 1:
                        # Adjusted Rand Index: Measures clustering similarity adjusted for chance
                        # Range: [-1, 1] where 1 is perfect agreement, 0 is random chance
                        ari = adjusted_rand_score(filtered_labels1, filtered_labels2)
                        
                        # Adjusted Mutual Information: Information-theoretic similarity measure
                        # Range: [0, 1] where 1 is perfect agreement
                        ami = adjusted_mutual_info_score(filtered_labels1, filtered_labels2)
                        
                        results['pairwise_scores'][f"{col1}_{col2}"] = {
                            'ari': ari,
                            'ami': ami
                        }
                
                # Create cross-tabulation (contingency table)
                # This shows how points are distributed across clusters in both methods
                # Example: If col1="kmeans" with clusters 0,1,2 and col2="dbscan" with clusters 0,1,-1,
                # the cross-tab shows how many points from kmeans cluster 0 are in each dbscan cluster
                cross_tab = pd.crosstab(df[col1], df[col2])
                results['cross_tabs'][f"{col1}_{col2}"] = cross_tab
    
    return results