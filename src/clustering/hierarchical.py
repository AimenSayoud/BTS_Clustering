import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from typing import List, Dict, Tuple, Optional, Any
import logging
from .base import ClusteringAlgorithm

logger = logging.getLogger(__name__)

class HierarchicalClusterer(ClusteringAlgorithm):
    """
    Hierarchical clustering implementation for BTS data.
    
    Hierarchical clustering is a connectivity-based clustering algorithm that builds nested clusters 
    by merging or splitting them successively. It creates a tree-like hierarchy of clusters (dendrogram)
    that can be cut at different levels to obtain different numbers of clusters.
    
    This implementation supports:
    - Multiple linkage methods (ward, average, complete, single)
    - Customizable distance metrics
    - Sampling strategies for large datasets
    - Evaluation metrics for cluster quality assessment
    - Classifier-based prediction for scaling to large datasets
    
    Unlike K-Means, hierarchical clustering does not require the number of clusters to be specified 
    in advance, though it is needed when extracting the final clustering from the dendrogram.
    """
    
    def determine_parameters(self, df: pd.DataFrame, features: List[str], 
                            max_clusters: int = 10, methods: List[str] = None,
                            standardize: bool = True,
                            max_samples: int = 1000,
                            output_path: Optional[str] = None,
                            plot_prefix: Optional[str] = None) -> Dict[str, Any]:
        """
        Determine optimal parameters for hierarchical clustering.
        
        This method evaluates different combinations of linkage methods and cluster counts
        to find the parameters that produce the most well-separated and cohesive clusters.
        For large datasets, it uses sampling to make the computation tractable.
        
        The evaluation is based on silhouette score:
        - Silhouette score: Measures how similar an object is to its own cluster compared to other clusters
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data containing features for clustering
        features : List[str]
            List of feature columns to use for clustering (e.g., performance metrics, spatial features)
        max_clusters : int, optional
            Maximum number of clusters to try in parameter search, by default 10
        methods : List[str], optional
            Linkage methods to try, by default ['ward', 'average', 'complete']
            - 'ward': Minimizes variance within clusters (works well for balanced cluster sizes)
            - 'average': Uses average distance between clusters (more robust to outliers)
            - 'complete': Uses maximum distance between clusters (sensitive to outliers)
            - 'single': Uses minimum distance between clusters (tends to create elongated clusters)
        standardize : bool, optional
            Whether to standardize features before clustering (strongly recommended for
            ward linkage method which assumes spherical clusters), by default True
        max_samples : int, optional
            Maximum number of samples to use for linkage calculation to manage computational
            complexity. For datasets larger than this, random sampling is applied, by default 1000
        output_path : Optional[str], optional
            Path to save output plots (dendrograms and evaluation metrics), by default None
        plot_prefix : Optional[str], optional
            Prefix for plot filenames to organize outputs, by default None
            
        Returns
        -------
        Dict[str, Any]
            Dictionary with evaluation metrics and recommended parameters, containing:
            - 'methods': Evaluated linkage methods
            - 'n_clusters': Evaluated cluster counts
            - 'metrics': Dictionary of validation metrics for each method and cluster count
            - 'best_params': Dictionary with the best method, n_clusters, and silhouette score
        """
        # Default methods if not provided - these represent the most commonly used linkage methods
        # 'ward' minimizes variance and works well for most datasets but assumes equal-sized clusters
        # 'average' and 'complete' are more flexible and robust to different cluster shapes
        if methods is None:
            methods = ['ward', 'average', 'complete']
        
        # Prepare data
        X = df[features].values
        
        # Standardize if requested
        # Standardization is particularly important for Ward's method, which assumes features
        # are on comparable scales. It ensures all features contribute equally to distance calculations.
        if standardize:
            X = StandardScaler().fit_transform(X)
        
        # Sample data if very large 
        # Hierarchical clustering has O(n²) memory complexity and O(n³) time complexity,
        # making it computationally intensive for large datasets
        if len(X) > max_samples:
            logger.info(f"Sampling {max_samples} out of {len(X)} data points for parameter determination")
            np.random.seed(42)  # Fixed seed for reproducibility
            sample_indices = np.random.choice(len(X), max_samples, replace=False)
            X_sample = X[sample_indices]
        else:
            X_sample = X
            sample_indices = None
        
        # Results storage
        results = {
            'methods': methods,
            'n_clusters': list(range(2, max_clusters + 1)),
            'metrics': {},
            'best_params': {}
        }
        
        # Try different methods
        for method in methods:
            logger.info(f"Computing linkage matrix for method: {method}")
            
            try:
                # Compute linkage matrix
                # The linkage matrix encodes the hierarchical clustering as a binary tree
                # Each row represents a node/merge in the tree with format:
                # [idx1, idx2, distance, sample_count]
                Z = linkage(X_sample, method=method)
                
                # Store metrics for different cluster counts
                method_metrics = {
                    'silhouette': []      # Higher is better: well-separated, cohesive clusters
                }
                
                # Try different cluster counts
                for n_clusters in range(2, max_clusters + 1):
                    # Extract clusters by cutting the dendrogram at n_clusters
                    # criterion='maxclust' ensures exactly n_clusters is produced
                    # The -1 in the subtraction converts to 0-based indexing
                    labels = fcluster(Z, n_clusters, criterion='maxclust') - 1
                    
                    # Calculate metrics
                    method_metrics['silhouette'].append(silhouette_score(X_sample, labels))
                    
                    logger.info(f"Method={method}, n_clusters={n_clusters}, "
                            f"Silhouette={method_metrics['silhouette'][-1]:.4f}")
                
                results['metrics'][method] = method_metrics
                
                # Save dendrogram if output_path is provided
                if output_path and plot_prefix:
                    import matplotlib.pyplot as plt
                    import os
                    
                    plt.figure(figsize=(12, 8))
                    # Truncated dendrogram to make it more readable
                    # p=10 means show only the last 10 merges at the top level
                    # truncate_mode='level' uses the distance in the tree to determine what to collapse
                    dendrogram(Z, p=10, truncate_mode='level')
                    plt.title(f'Hierarchical Clustering Dendrogram ({method})', fontsize=14)
                    plt.xlabel('Sample index or (cluster size)', fontsize=12)
                    plt.ylabel('Distance', fontsize=12)
                    dendrogram_path = os.path.join(output_path, f"{plot_prefix}_dendrogram_{method}.png")
                    plt.savefig(dendrogram_path)
                    plt.close()
                    
                    # Plot silhouette scores - higher values indicate better clustering
                    plt.figure(figsize=(10, 6))
                    plt.plot(range(2, max_clusters + 1), method_metrics['silhouette'], 'ro-')
                    plt.xlabel('Number of clusters')
                    plt.ylabel('Silhouette Score')
                    plt.title(f'Silhouette Scores for {method} Linkage')
                    plt.grid(True, alpha=0.3)
                    silhouette_path = os.path.join(output_path, f"{plot_prefix}_silhouette_{method}.png")
                    plt.savefig(silhouette_path)
                    plt.close()
                    
                    logger.info(f"Saved hierarchical clustering plots for {method} to {output_path}")
            
            except Exception as e:
                logger.error(f"Error computing linkage for method {method}: {e}")
                results['metrics'][method] = None
        
        # Find best parameters based on silhouette score (higher is better)
        # This identifies the combination of linkage method and cluster count
        # that produces the most distinct and cohesive clusters
        best_method = None
        best_n_clusters = None
        best_silhouette = -1
        
        for method in methods:
            if results['metrics'][method] is not None:
                # Get silhouette scores
                silhouette_scores = results['metrics'][method]['silhouette']
                
                # Find best score
                max_idx = np.argmax(silhouette_scores)
                max_score = silhouette_scores[max_idx]
                
                if max_score > best_silhouette:
                    best_silhouette = max_score
                    best_method = method
                    best_n_clusters = range(2, max_clusters + 1)[max_idx]
        
        results['best_params'] = {
            'method': best_method,
            'n_clusters': best_n_clusters,
            'silhouette': best_silhouette
        }
        
        logger.info(f"Best parameters: method={best_method}, n_clusters={best_n_clusters}, "
                f"silhouette={best_silhouette:.4f}")
        
        return results    
    def run_clustering(self, df: pd.DataFrame, features: List[str], n_clusters: int = 4,
                      method: str = 'ward', standardize: bool = True, max_samples: int = 1000,
                      column_name: str = 'hierarchical_cluster') -> Tuple[pd.DataFrame, Dict]:
        """
        Run hierarchical clustering on BTS data.
        
        This method performs hierarchical clustering on the dataset and assigns cluster labels
        to each data point. For large datasets, it employs a hybrid approach combining sampling
        with a classifier-based prediction to scale efficiently.
        
        The process:
        1. If dataset is small enough, standard hierarchical clustering is applied
        2. For large datasets, hierarchical clustering is performed on a random sample
        3. A RandomForest classifier is trained on the sample to predict clusters for all points
        
        This approach preserves the hierarchical clustering's ability to find natural
        cluster structures while scaling to datasets that would otherwise be computationally
        infeasible for standard hierarchical clustering.
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data containing features for clustering
        features : List[str]
            List of feature columns to use for clustering
        n_clusters : int, optional
            Number of clusters to extract from the dendrogram, by default 4
        method : str, optional
            Linkage method to use ('ward', 'average', 'complete', 'single'), by default 'ward'
            - 'ward': Minimizes variance within clusters (works well for balanced clusters)
            - 'average': Uses average distance between clusters (more robust to outliers)
            - 'complete': Uses maximum distance between clusters (sensitive to outliers)
            - 'single': Uses minimum distance between clusters (creates elongated clusters)
        standardize : bool, optional
            Whether to standardize features before clustering (strongly recommended for
            ward linkage which assumes spherical clusters), by default True
        max_samples : int, optional
            Maximum number of samples to use for hierarchical clustering directly, by default 1000.
            For datasets larger than this, a hybrid approach with sampling and classifier-based
            prediction is used to make the computation tractable.
        column_name : str, optional
            Name for the cluster column in the result DataFrame, by default 'hierarchical_cluster'
            
        Returns
        -------
        Tuple[pd.DataFrame, Dict]
            DataFrame with cluster assignments and dictionary containing:
            - 'linkage_matrix': The hierarchical clustering linkage matrix
            - 'method': Linkage method used
            - 'features': Features used for clustering
            - 'evaluation': Dictionary of evaluation metrics
            - 'cluster_stats': Statistics for each cluster
            - 'scaler': Scaler used for standardization (if applicable)
        """
        # Prepare data
        X = df[features].values
        
        # Standardize if requested
        # This is particularly important for Ward's method which assumes equal feature scales
        scaler = None
        if standardize:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        # If dataset is large, use sampling combined with classifier-based prediction
        # This hybrid approach allows hierarchical clustering to scale to large datasets
        # by performing the actual hierarchical clustering on a representative sample,
        # then using a classifier to extend the labels to the full dataset
        if len(X) > max_samples:
            logger.info(f"Large dataset detected ({len(X)} samples). Using sampling for hierarchical clustering.")
            
            # Save original indices
            original_indices = np.arange(len(X))
            
            # Sample data
            # Using fixed random seed for reproducibility
            np.random.seed(42)
            sample_indices = np.random.choice(len(X), max_samples, replace=False)
            X_sample = X[sample_indices]
            
            # Compute linkage on sample
            # This is the computational bottleneck for hierarchical clustering (O(n³))
            # By using a sample, we reduce this to O(max_samples³)
            Z = linkage(X_sample, method=method)
            
            # Extract clusters from sample by cutting the dendrogram at n_clusters
            # The -1 converts to 0-based indexing for easier handling
            sample_labels = fcluster(Z, n_clusters, criterion='maxclust') - 1
            
            # Train a classifier to predict cluster for all points
            # Random Forest is chosen because:
            # 1. It handles non-linear decision boundaries well
            # 2. It's robust to feature scaling and can work with mixed feature types
            # 3. It provides feature importances for interpretation
            logger.info("Training a classifier to predict clusters for all data points...")
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_sample, sample_labels)
            
            # Predict clusters for all points
            # This extends the hierarchical clustering to the full dataset
            cluster_labels = clf.predict(X)
            
            linkage_matrix = Z
            logger.info(f"Used sampling and classifier-based prediction for {len(X)} data points")
        else:
            # Standard approach for smaller datasets
            # Computing the full linkage matrix directly
            Z = linkage(X, method=method)
            cluster_labels = fcluster(Z, n_clusters, criterion='maxclust') - 1  # 0-based indexing
            linkage_matrix = Z
            logger.info(f"Computed full linkage matrix for {len(X)} data points")
        
        # Add cluster labels to dataframe
        df_with_clusters = df.copy()
        df_with_clusters[column_name] = cluster_labels
        
        # Evaluate results using internal validation metrics
        eval_metrics = self.evaluate(df, features, cluster_labels)
        
        # Calculate cluster statistics to understand cluster characteristics
        # These statistics help interpret the meaning of each cluster
        cluster_stats = {}
        for i in range(n_clusters):
            cluster_df = df_with_clusters[df_with_clusters[column_name] == i]
            
            # Calculate mean values for all features and count
            stats = {
                'count': len(cluster_df),  # Number of sites in this cluster
                'percentage': len(cluster_df) / len(df) * 100  # Percentage of total sites
            }
            
            # Add mean values for all numeric columns
            # This helps characterize each cluster's profile
            for col in df.select_dtypes(include=np.number).columns:
                stats[f'mean_{col}'] = cluster_df[col].mean()
            
            cluster_stats[i] = stats
        
        # Return results
        results = {
            'linkage_matrix': linkage_matrix,
            'method': method,
            'features': features,
            'evaluation': eval_metrics,
            'cluster_stats': cluster_stats,
            'scaler': scaler
        }
        
        return df_with_clusters, results
    
    def evaluate(self, df: pd.DataFrame, features: List[str], labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate hierarchical clustering results.
        
        This method calculates internal validation metrics to assess the quality
        of the hierarchical clustering results. These metrics measure cluster
        cohesion (how close points within a cluster are) and separation (how well
        separated different clusters are).
        
        Parameters
        ----------
        df : pd.DataFrame
            Processed BTS data used for clustering
        features : List[str]
            List of feature columns used for clustering
        labels : np.ndarray
            Cluster labels assigned by hierarchical clustering
            
        Returns
        -------
        Dict[str, float]
            Dictionary of evaluation metrics:
            - 'silhouette': Silhouette score (-1 to 1, higher is better)
        """
        # Prepare data
        X = df[features].values
        
        # Calculate metrics
        metrics = {
            # Silhouette: Measures how similar points are to their own cluster vs other clusters
            # Range: [-1, 1], where 1 means dense, well-separated clusters
            'silhouette': silhouette_score(X, labels),
            
            # Convergence information - always True for hierarchical clustering
            'converged': True  # For consistency with KMeans interface
        }
        
        return metrics

# Legacy functions for backward compatibility
def run_hierarchical_clustering(df: pd.DataFrame, features: List[str], 
                               n_clusters: int = 4, method: str = 'ward') -> Tuple[pd.DataFrame, Dict]:
    """
    Legacy function to run hierarchical clustering on BTS data.
    
    This function is maintained for backward compatibility with existing code.
    New implementations should use the HierarchicalClusterer class instead.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data
    features : List[str]
        List of feature columns to use for clustering
    n_clusters : int, optional
        Number of clusters, by default 4
    method : str, optional
        Linkage method, by default 'ward'
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        DataFrame with cluster assignments and linkage matrix
    """
    logger.warning("Using legacy run_hierarchical_clustering function. Consider using HierarchicalClusterer class instead.")
    clusterer = HierarchicalClusterer()
    return clusterer.run_clustering(df, features, n_clusters=n_clusters, method=method)