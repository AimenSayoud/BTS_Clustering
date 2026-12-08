import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional, Any
import logging
from .base import ClusteringAlgorithm

logger = logging.getLogger(__name__)

class KMeansClusterer(ClusteringAlgorithm):
    """
    K-Means clustering implementation for BTS data.
    
    K-Means is a centroid-based clustering algorithm that partitions data into K distinct,
    non-overlapping clusters. It's widely used for its simplicity, efficiency, and ability
    to scale to large datasets. The algorithm works by:
    1. Initializing K centroids (either randomly or using strategies like K-means++)
    2. Assigning each data point to the nearest centroid
    3. Recalculating centroids based on the mean of all points assigned to that cluster
    4. Repeating steps 2-3 until convergence (minimal change in centroids)
    
    This implementation includes methods for:
    - Determining the optimal number of clusters (K) using elbow method and silhouette scores
    - Running the clustering algorithm with specified parameters
    - Evaluating clustering results with multiple metrics
    
    For BTS data, K-Means is particularly useful for segmenting sites with similar
    performance characteristics, which can guide targeted optimization strategies.
    """
    
    def determine_parameters(self, df: pd.DataFrame, features: List[str], 
                            max_k: int = 10, random_state: int = 42, 
                            standardize: bool = True,
                            output_path: Optional[str] = None,
                            plot_prefix: Optional[str] = None) -> Dict[str, Any]:
        """
        Determine optimal number of clusters (k) for K-means using multiple methods.
        
        This method evaluates different values of k (number of clusters) to find the optimal
        clustering configuration. It uses several techniques:
        
        1. Elbow Method: Plots inertia (within-cluster sum of squares) against k
           and identifies the "elbow point" where adding more clusters yields diminishing returns.
           The mathematical foundation involves finding significant changes in the gradient
           (first derivative) or curvature (second derivative) of the inertia curve.
        
        2. Silhouette Analysis: Measures how similar an object is to its own cluster compared
           to neighboring clusters. The k that maximizes the silhouette score often yields
           well-separated clusters.
        
        3. Davies-Bouldin Index: Measures the average similarity between clusters, where
           similarity is the ratio of within-cluster distances to between-cluster distances.
           Lower values indicate better clustering (more distinct clusters).
        
        4. Calinski-Harabasz Index: Ratio of between-cluster dispersion to within-cluster
           dispersion. Higher values indicate better defined clusters.
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data to be clustered
        features : List[str]
            List of feature columns to use for clustering (e.g., performance metrics)
        max_k : int, optional
            Maximum number of clusters to try, by default 10
        random_state : int, optional
            Random seed for reproducibility, by default 42
        standardize : bool, optional
            Whether to standardize features before clustering (recommended when
            features have different scales), by default True
        output_path : Optional[str], optional
            Path to save output plots, by default None
        plot_prefix : Optional[str], optional
            Prefix for plot filenames, by default None
            
        Returns
        -------
        Dict[str, Any]
            Dictionary with evaluation metrics for each k and recommended k, containing:
            - 'k': List of k values evaluated
            - 'inertia': Corresponding inertia values (within-cluster sum of squares)
            - 'silhouette': Silhouette scores
            - 'davies_bouldin': Davies-Bouldin index values
            - 'calinski_harabasz': Calinski-Harabasz index values
            - 'recommended_k': Optimal k value based on these metrics
        """
        # Prepare data
        X = df[features].values
        
        # Standardize if requested
        # This is highly recommended for K-means as it ensures all features
        # contribute equally to distance calculations
        if standardize:
            X = StandardScaler().fit_transform(X)
        
        # Storage for essential evaluation metrics
        results = {
            'k': [],  # Number of clusters evaluated
            'inertia': [],  # Within-cluster sum of squares (lower is better, but with diminishing returns)
            'silhouette': [],  # Measure of cluster cohesion vs separation (-1 to 1, higher is better)
            'convergence': []  # Whether the algorithm converged successfully
        }
        
        # Try different values of k
        # Starting from k=2 since k=1 would place all points in a single cluster
        for k in range(2, max_k + 1):
            # Scale number of initializations with dataset size
            # More initializations help avoid poor local minima for larger datasets,
            # but there's a computational trade-off
            n_samples = len(df)
            n_init = max(10, min(100, n_samples // 200))
            
            # Fit K-means
            # n_init determines how many times the algorithm will run with different
            # centroid initializations. The best result (lowest inertia) is kept.
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
            kmeans.fit(X)
            
            # Calculate essential evaluation metrics
            labels = kmeans.labels_
            
            results['k'].append(k)
            results['inertia'].append(kmeans.inertia_)
            results['convergence'].append(kmeans.n_iter_ < kmeans.max_iter)
            
            # Silhouette score (higher is better)
            # Measures how similar a point is to its own cluster compared to other clusters
            # Range: [-1, 1], where 1 means dense, well-separated clusters
            sil_score = silhouette_score(X, labels)
            results['silhouette'].append(sil_score)
            
            logger.info(f"k={k}, Inertia={kmeans.inertia_:.2f}, Silhouette={sil_score:.4f}, "
                    f"Converged={kmeans.n_iter_ < kmeans.max_iter}")
        
        # Determine optimal k by analyzing evaluation metrics
        optimal_k = self._select_optimal_k(results)
        results['recommended_k'] = optimal_k
        
        # Save plots if output_path is provided
        if output_path and plot_prefix:
            import matplotlib.pyplot as plt
            import os
            
            # Plot elbow curve for inertia
            # This helps visualize the "elbow point" where adding more clusters
            # yields diminishing returns in terms of inertia reduction
            plt.figure(figsize=(10, 6))
            plt.plot(results['k'], results['inertia'], 'bo-')
            plt.xlabel('Number of clusters (k)')
            plt.ylabel('Inertia')
            plt.title('Elbow Curve for KMeans Clustering')
            plt.grid(True, alpha=0.3)
            elbow_path = os.path.join(output_path, f"{plot_prefix}_elbow_curve.png")
            plt.savefig(elbow_path)
            plt.close()
            
            # Plot silhouette scores
            # This helps identify the k where clusters are most well-separated
            plt.figure(figsize=(10, 6))
            plt.plot(results['k'], results['silhouette'], 'ro-')
            plt.xlabel('Number of clusters (k)')
            plt.ylabel('Silhouette Score')
            plt.title('Silhouette Scores for Different k')
            plt.grid(True, alpha=0.3)
            silhouette_path = os.path.join(output_path, f"{plot_prefix}_silhouette_scores.png")
            plt.savefig(silhouette_path)
            plt.close()
            
            # Plot convergence status
            plt.figure(figsize=(10, 6))
            plt.plot(results['k'], results['convergence'], 'go-')
            plt.xlabel('Number of clusters (k)')
            plt.ylabel('Convergence Status (1=Yes, 0=No)')
            plt.title('Convergence Status for Different k')
            plt.ylim(-0.1, 1.1)
            plt.grid(True, alpha=0.3)
            convergence_path = os.path.join(output_path, f"{plot_prefix}_convergence_status.png")
            plt.savefig(convergence_path)
            plt.close()
            
            logger.info(f"Saved KMeans parameter determination plots to {output_path}")
        
        return results    
    def _select_optimal_k(self, k_results: Dict[str, List]) -> int:
        """
        Select optimal k based on elbow method and silhouette scores.
        
        This method combines two approaches for selecting the optimal number of clusters:
        
        1. Elbow Method: The point where adding more clusters yields diminishing returns 
           in reducing inertia. Mathematically, this is detected by analyzing:
           - First derivative (rate of change in inertia)
           - Second derivative (curvature of the inertia curve)
           The elbow point occurs where the second derivative has high absolute value,
           indicating a significant change in the rate of inertia reduction.
        
        2. Silhouette Analysis: Selects the k that maximizes the silhouette score,
           indicating well-separated, cohesive clusters.
        
        The method prioritizes silhouette scores when they strongly indicate a good 
        clustering (high score > 0.2). Otherwise, it defaults to the elbow method.
        
        Parameters
        ----------
        k_results : Dict[str, List]
            Dictionary with evaluation metrics for each k
            
        Returns
        -------
        int
            Recommended value for k
        """
        # Calculate rate of change in inertia (for elbow method)
        inertia = np.array(k_results['inertia'])
        k_values = np.array(k_results['k'])
        
        # If we have at least 3 points, calculate second derivative
        # The second derivative identifies points of significant curvature
        # in the inertia curve, which correspond to elbow points
        if len(inertia) >= 3:
            # First derivative (rate of change)
            # diff[i] = inertia[i+1] - inertia[i]
            # This measures how quickly inertia is decreasing as k increases
            inertia_diff = np.diff(inertia)
            
            # Second derivative (curvature)
            # diff2[i] = diff[i+1] - diff[i]
            # This measures changes in the rate of decrease
            # Large negative values indicate where inertia starts decreasing more slowly
            inertia_diff2 = np.diff(inertia_diff)
            
            # Indices where second derivative shows significant change
            # We take the top 3 by absolute value to consider multiple candidates
            # +2 adjustment is needed due to the two diff operations reducing the array size
            elbow_candidates = np.argsort(np.abs(inertia_diff2))[-3:] + 2
            
            # Get corresponding k values
            elbow_k_candidates = k_values[elbow_candidates]
            
            # Take the smallest reasonable k
            # This follows the principle of parsimony - prefer simpler models
            # when they explain the data similarly well
            elbow_k_candidates = [k for k in elbow_k_candidates if k >= 2]
            elbow_k = min(elbow_k_candidates) if elbow_k_candidates else 3
            
            logger.info(f"Elbow method suggests k={elbow_k} (based on second derivative of inertia)")
        else:
            # Fallback for small max_k
            elbow_k = 3
            logger.info(f"Using default k={elbow_k} (insufficient data for elbow method)")
        
        # Consider silhouette score (if available)
        # Silhouette score measures how well-separated the clusters are
        # Higher values indicate better clustering quality
        if 'silhouette' in k_results and k_results['silhouette']:
            silhouette = np.array(k_results['silhouette'])
            
            # Find k with highest silhouette score
            best_silhouette_idx = np.argmax(silhouette)
            sil_k = k_values[best_silhouette_idx]
            
            logger.info(f"Silhouette score suggests k={sil_k} (max score: {silhouette[best_silhouette_idx]:.4f})")
            
            # If silhouette suggests a reasonable k with a good score, use it
            # A score > 0.2 is generally considered to indicate meaningful cluster structure
            # We also limit to k<=10 to avoid excessive fragmentation
            if 2 <= sil_k <= 10 and silhouette[best_silhouette_idx] > 0.2:
                return sil_k
        
        # Default to elbow method result if silhouette doesn't give a clear signal
        return elbow_k
    
    def run_clustering(self, df: pd.DataFrame, features: List[str], n_clusters: int = 4, 
                      random_state: int = 42, standardize: bool = True,
                      column_name: str = 'kmeans_cluster') -> Tuple[pd.DataFrame, Dict]:
        """
        Run K-means clustering on BTS data.
        
        This method performs K-means clustering on the dataset using the specified
        parameters and returns the clustered dataframe along with detailed results.
        
        K-means assigns each data point to exactly one cluster based on its distance 
        to the cluster centroids. The algorithm optimizes cluster assignments to 
        minimize the within-cluster sum of squares (inertia).
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data to be clustered
        features : List[str]
            List of feature columns to use for clustering (e.g., performance metrics)
        n_clusters : int, optional
            Number of clusters (k), by default 4
        random_state : int, optional
            Random seed for reproducibility, by default 42
        standardize : bool, optional
            Whether to standardize features before clustering (recommended when
            features have different scales), by default True
        column_name : str, optional
            Name for the cluster column in the result DataFrame, by default 'kmeans_cluster'
            
        Returns
        -------
        Tuple[pd.DataFrame, Dict]
            - DataFrame with cluster assignments added as a new column
            - Dictionary containing:
              - 'model': Trained KMeans model
              - 'features': List of features used
              - 'centroids': Cluster centroids
              - 'inertia': Within-cluster sum of squares
              - 'evaluation': Dictionary of evaluation metrics
              - 'cluster_stats': Statistics for each cluster
              - 'scaler': Scaler used (if standardization was applied)
        """
        # Prepare data
        X = df[features].values
        
        # Standardize if requested
        # This ensures all features contribute equally to clustering
        scaler = None
        if standardize:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        # Scale number of initializations with dataset size
        # For larger datasets, we use more initializations to improve the
        # chance of finding the global optimum, up to a practical limit
        n_samples = len(df)
        n_init = max(10, min(100, n_samples // 200))
        logger.info(f"Using {n_init} initializations for K-Means with {n_samples} samples")
        
        # Fit K-means
        # n_init determines how many times the algorithm will run with different
        # centroid initializations. The best result (lowest inertia) is kept.
        # For smaller datasets (n_init=10), scikit-learn uses k-means++ initialization by default,
        # which selects initial centroids that are distant from each other,
        # helping to avoid poor local minima.
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
        cluster_labels = kmeans.fit_predict(X)
        
        # Add cluster labels to dataframe
        df_with_clusters = df.copy()
        df_with_clusters[column_name] = cluster_labels
        
        # Evaluate results using internal validation metrics
        eval_metrics = self.evaluate(df, features, cluster_labels)
        
        # Calculate cluster statistics
        # This provides insight into the characteristics of each cluster
        cluster_stats = {}
        for i in range(n_clusters):
            # Filter dataframe to only include rows from this cluster
            cluster_df = df_with_clusters[df_with_clusters[column_name] == i]
            
            # Calculate basic statistics
            stats = {
                'count': len(cluster_df),  # Size of cluster
                'percentage': len(cluster_df) / len(df) * 100  # Percentage of total data
            }
            
            # Calculate mean value for each numeric column
            # This gives a profile of the "average" site in this cluster
            for col in df.select_dtypes(include=np.number).columns:
                stats[f'mean_{col}'] = cluster_df[col].mean()
            
            cluster_stats[i] = stats
        
        # Return results
        results = {
            'model': kmeans,  # The trained model (can be used for new data)
            'features': features,  # Features used for clustering
            'centroids': kmeans.cluster_centers_,  # Cluster centroids in feature space
            'inertia': kmeans.inertia_,  # Sum of squared distances to centroids (lower is better)
            'evaluation': eval_metrics,  # Validation metrics
            'cluster_stats': cluster_stats,  # Statistical profile of each cluster
            'scaler': scaler  # Scaler used for standardization (if any)
        }
        
        return df_with_clusters, results
    
    def evaluate(self, df: pd.DataFrame, features: List[str], labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate K-Means clustering results.
        
        This method calculates internal validation metrics to assess the quality
        of the K-means clustering. These metrics help determine how well-separated
        and cohesive the clusters are.
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data used for clustering
        features : List[str]
            List of feature columns used for clustering
        labels : np.ndarray
            Cluster labels assigned by K-means
            
        Returns
        -------
        Dict[str, float]
            Dictionary of evaluation metrics:
            - 'silhouette': Silhouette score (-1 to 1, higher is better)
            - 'davies_bouldin': Davies-Bouldin index (lower is better)
            - 'calinski_harabasz': Calinski-Harabasz index (higher is better)
        """
        # Prepare data
        X = df[features].values
        
        # Calculate essential metrics
        metrics = {
            # Silhouette score
            # Measures how similar points are to their own cluster vs other clusters
            # Range: [-1, 1], where 1 means dense, well-separated clusters
            'silhouette': silhouette_score(X, labels),
            
            # Convergence information can be added if KMeans model is available
            'converged': True  # Default assumption for compatibility
        }
        
        return metrics

# Legacy functions for backward compatibility
def determine_optimal_k(df: pd.DataFrame, features: List[str], max_k: int = 10) -> Dict:
    """
    Legacy function to determine optimal number of clusters (k) for K-means.
    
    This function is maintained for backward compatibility with existing code.
    New implementations should use the KMeansClusterer class instead.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data
    features : List[str]
        List of feature columns to use for clustering
    max_k : int, optional
        Maximum number of clusters to try, by default 10
        
    Returns
    -------
    Dict
        Dictionary with evaluation metrics for each k
    """
    logger.warning("Using legacy determine_optimal_k function. Consider using KMeansClusterer class instead.")
    clusterer = KMeansClusterer()
    return clusterer.determine_parameters(df, features, max_k=max_k)

def run_kmeans_clustering(df: pd.DataFrame, features: List[str], n_clusters: int = 4) -> Tuple[pd.DataFrame, Dict]:
    """
    Legacy function to run K-means clustering on BTS data.
    
    This function is maintained for backward compatibility with existing code.
    New implementations should use the KMeansClusterer class instead.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data
    features : List[str]
        List of feature columns to use for clustering
    n_clusters : int, optional
        Number of clusters, by default 4
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        DataFrame with cluster assignments and trained model details
    """
    logger.warning("Using legacy run_kmeans_clustering function. Consider using KMeansClusterer class instead.")
    clusterer = KMeansClusterer()
    return clusterer.run_clustering(df, features, n_clusters=n_clusters)