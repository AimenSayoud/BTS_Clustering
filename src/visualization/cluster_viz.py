import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Any, Dict, List, Optional, Tuple, Literal, Union
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import logging
import time

logger = logging.getLogger(__name__)

def plot_cluster_profiles(df: pd.DataFrame, cluster_column: str, 
                         kpi_columns: List[str], figsize_config: Any = None,
                         normalized: bool = True, cmap: str = "YlGnBu",
                         export_data: bool = False, export_path: str = None) -> plt.Figure:
    """
    Create a heatmap showing the mean of each KPI for each cluster.
    
    This visualization helps understand the characteristics of each cluster by showing
    how KPI values differ across clusters. It provides a comprehensive view of what
    makes each cluster distinct in terms of its performance, traffic, or other metrics.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments
    cluster_column : str
        Column name containing cluster labels
    kpi_columns : List[str]
        List of KPI columns to include in profile visualization
    figsize_config : Any, optional
        Configuration for figure size, by default None.
        Can be a tuple (width, height) or a dictionary with 'default_figsize' key.
    normalized : bool, optional
        Whether to normalize values across clusters, by default True.
        If True, values are scaled to 0-1 range for better visualization of patterns.
        If False, absolute values are used (may be harder to compare if scales differ).
    cmap : str, optional
        Colormap to use, by default "YlGnBu"
    export_data : bool, optional
        Whether to export the plot data to a CSV file, by default False
    export_path : str, optional
        Path to save the CSV file, by default None.
        If None and export_data is True, will use a default filename.
        
    Returns
    -------
    plt.Figure
        Figure object containing the cluster profile heatmap
    """
    # Process figsize configuration with robust error handling
    # Default figsize if configuration is invalid or missing
    figsize = (12, 8)
    
    try:
        if figsize_config is not None:
            # If figsize_config is a dictionary with default_figsize
            if isinstance(figsize_config, dict) and 'default_figsize' in figsize_config:
                default_figsize = figsize_config['default_figsize']
                
                # Convert to tuple of floats
                if isinstance(default_figsize, (list, tuple)) and len(default_figsize) >= 2:
                    width = float(default_figsize[0])
                    height = float(default_figsize[1])
                    figsize = (width, height)
                # Fall back to defaults for invalid configuration
            
    except (ValueError, TypeError, IndexError):
        # If any error occurs during conversion, use the default figsize
        logger.warning(f"Invalid figsize configuration: {figsize_config}. Using default (12, 8)")
    
    # Final safety check for figsize validity
    if not (isinstance(figsize, tuple) and len(figsize) == 2 and 
            all(isinstance(x, (int, float)) for x in figsize)):
        figsize = (12, 8)
    
    #----------------------------------------------------------------------------------------#
    # Calculate mean KPI values for each cluster
    #----------------------------------------------------------------------------------------#
    # Group by cluster and calculate mean for each KPI
    cluster_means = df.groupby(cluster_column)[kpi_columns].mean()
    
    # Sort cluster labels if they are numeric
    try:
        if cluster_means.index.dtype == 'int64':
            # Special handling for noise cluster (-1) - can occur in various algorithms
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
    
    #----------------------------------------------------------------------------------------#
    # Normalize data if requested
    #----------------------------------------------------------------------------------------#
    if normalized:
        # Standardize the means for better visualization (0-1 scale per KPI)
        # This helps compare patterns when KPIs have very different scales
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        plot_data = pd.DataFrame(
            scaler.fit_transform(cluster_means),
            index=cluster_means.index,
            columns=cluster_means.columns
        )
        title_suffix = "(Normalized)"
    else:
        # Use absolute values
        plot_data = cluster_means
        title_suffix = "(Absolute Values)"
    
    #----------------------------------------------------------------------------------------#
    # Create heatmap visualization
    #----------------------------------------------------------------------------------------#
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Rename index for noise cluster if present
    if -1 in plot_data.index:
        plot_data = plot_data.rename(index={-1: 'Noise'})
    
    # Plot heatmap
    # Use transpose to show clusters as columns and KPIs as rows
    # This is typically more readable for many KPIs
    sns.heatmap(plot_data.T, annot=True, cmap=cmap, 
               fmt=".2f", cbar_kws={'label': 'Value'})
    
    # Set titles and labels
    ax.set_title(f'Cluster Profiles for {cluster_column} {title_suffix}', fontsize=14)
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('KPI', fontsize=12)
    
    # Export plot data if requested
    if export_data:
        # Use default filename if export_path is not provided
        if export_path is None:
            normalized_str = "normalized" if normalized else "absolute"
            export_path = f"cluster_profiles_{cluster_column}_{normalized_str}.csv"
        
        # Export the original cluster means data
        try:
            # Rename index for noise cluster if present for the exported data
            export_df = cluster_means.copy()
            if -1 in export_df.index:
                export_df = export_df.rename(index={-1: 'Noise'})
            
            # Save to CSV
            export_df.to_csv(export_path)
            logger.info(f"Exported cluster profile data to {export_path}")
        except Exception as e:
            logger.error(f"Failed to export cluster profile data: {e}")
    
    return fig

def plot_dimensionality_reduction(df: pd.DataFrame, feature_columns: List[str], 
                          cluster_column: str, figsize_config: Any = None,
                          standardize: bool = True, n_components: int = 2,
                          alpha: float = 0.7, method: str = 'pca',
                          tsne_perplexity: int = 30, tsne_iterations: int = 1000,
                          tsne_learning_rate: Union[str, float] = 'auto',
                          export_data: bool = False, export_path: str = None) -> plt.Figure:
    """
    Plot clusters in 2D reduced space using PCA or t-SNE for visualization.
    
    This function performs dimensionality reduction using either:
    1. Principal Component Analysis (PCA): Linear technique that preserves global structure
       but may miss local patterns.
    2. t-Distributed Stochastic Neighbor Embedding (t-SNE): Non-linear technique that 
       preserves local structure and often provides better cluster visualization.
    
    The reduced 2D representation helps visualize how well clusters are separated
    and identify any overlap or outliers in the clustering results.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments
    feature_columns : List[str]
        Columns used for clustering (high-dimensional space to reduce)
    cluster_column : str
        Column name containing cluster labels
    figsize_config : Any, optional
        Configuration for figure size, by default None.
        Can be a tuple (width, height) or a dictionary with 'default_figsize' key.
    standardize : bool, optional
        Whether to standardize features before reduction, by default True.
        Standardization is recommended to give all features equal weight.
    n_components : int, optional
        Number of components to compute, by default 2.
        For visualization, this should typically be 2 or 3.
    alpha : float, optional
        Transparency of points in the plot, by default 0.7.
        Useful when many points overlap.
    method : str, optional
        Dimensionality reduction method to use ('pca' or 'tsne'), by default 'pca'.
        - 'pca': Faster, preserves global structure
        - 'tsne': Better for visualizing clusters, preserves local structure
    tsne_perplexity : int, optional
        Perplexity parameter for t-SNE, by default 30.
        Typically between 5-50. Higher values consider more global structure.
    tsne_iterations : int, optional
        Maximum number of iterations for t-SNE optimization, by default 1000.
    tsne_learning_rate : Union[str, float], optional
        Learning rate for t-SNE, by default 'auto'.
        Use 'auto' for automatic selection or a float (typically 10-1000).
    export_data : bool, optional
        Whether to export the reduced dimension data to a CSV file, by default False
    export_path : str, optional
        Path to save the CSV file, by default None.
        If None and export_data is True, will use a default filename.
        
    Returns
    -------
    plt.Figure
        Figure object containing the cluster visualization in reduced space
    """
    # Handle figsize properly
    if figsize_config and isinstance(figsize_config, dict) and 'default_figsize' in figsize_config:
        try:
            # Ensure figsize is a tuple of numbers
            figsize = tuple(float(x) for x in figsize_config['default_figsize'])
        except (ValueError, TypeError):
            # Fallback to default if conversion fails
            figsize = (10, 8)
    else:
        figsize = (10, 8)  # default
    
    #----------------------------------------------------------------------------------------#
    # Extract features and apply dimensionality reduction
    #----------------------------------------------------------------------------------------#
    # Extract feature values
    X = df[feature_columns].values
    
    # Standardize features if requested (recommended for both PCA and t-SNE)
    if standardize:
        X = StandardScaler().fit_transform(X)
    
    # Apply selected dimensionality reduction method
    method = method.lower()  # Normalize method name
    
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
        
        # t-SNE doesn't provide variance explained, set to None
        var_explained = None
        method_name = "t-SNE"
    else:
        # Default to PCA
        logger.info(f"Applying PCA with n_components={n_components}")
        pca = PCA(n_components=n_components)
        X_reduced = pca.fit_transform(X)
        
        # Get variance explained for PCA
        var_explained = pca.explained_variance_ratio_
        method_name = "PCA"
    
    # Log execution time
    execution_time = time.time() - start_time
    logger.info(f"{method_name} completed in {execution_time:.2f} seconds")
    
    # Get cluster labels
    labels = df[cluster_column].values
    
    #----------------------------------------------------------------------------------------#
    # Create scatter plot of points in reduced space
    #----------------------------------------------------------------------------------------#
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)
    
    # Check for noise points (-1 labels) - can occur in various clustering algorithms
    has_noise = -1 in labels
    
    if has_noise:
        #----------------------------------------------------------------------------#
        # Special handling for clustering results with noise points
        #----------------------------------------------------------------------------#
        # Create custom colormap with black for noise
        import matplotlib.cm as cm
        
        # Sort unique labels to ensure consistent ordering
        unique_labels = sorted(set(labels))
        unique_labels.remove(-1)  # Remove noise label
        
        # Get number of actual clusters (excluding noise)
        n_clusters = len(unique_labels)
        
        # Generate colors for clusters using tab10 colormap
        colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
        
        # Add black for noise at the beginning of the colormap
        cmap = np.vstack(([0, 0, 0, 1], colors))  # Black for noise, colors for clusters
        
        # Create mapping from label to color index
        label_to_color = {-1: 0}  # Noise gets index 0 (black)
        for i, label in enumerate(unique_labels):
            label_to_color[label] = i + 1  # Regular clusters get indices 1, 2, 3, ...
        
        # Plot each cluster with its assigned color
        for label in [-1] + unique_labels:
            mask = labels == label
            if np.any(mask):
                color_idx = label_to_color[label]
                cluster_name = 'Noise' if label == -1 else f'Cluster {label}'
                ax.scatter(X_reduced[mask, 0], X_reduced[mask, 1], 
                          c=[cmap[color_idx]], alpha=alpha, 
                          label=cluster_name, s=50)
    else:
        #----------------------------------------------------------------------------#
        # Standard clustering visualization (K-Means, Hierarchical, etc.)
        #----------------------------------------------------------------------------#
        # Get unique cluster labels
        unique_labels = sorted(set(labels))
        n_clusters = len(unique_labels)
        
        # Use tab10 colormap for consistent colors
        colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
        
        # Plot each cluster
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if np.any(mask):
                ax.scatter(X_reduced[mask, 0], X_reduced[mask, 1], 
                          c=[colors[i]], alpha=alpha, 
                          label=f'Cluster {label}', s=50)
    
    # Customize plot
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(alpha=0.3)
    
    # Set axis labels based on method
    if method == 'tsne':
        ax.set_xlabel(f't-SNE Component 1', fontsize=12)
        ax.set_ylabel(f't-SNE Component 2', fontsize=12)
    else:
        # Add variance explained for PCA
        if var_explained is not None:
            ax.set_xlabel(f'PC1 ({var_explained[0]:.2%} variance)', fontsize=12)
            ax.set_ylabel(f'PC2 ({var_explained[1]:.2%} variance)', fontsize=12)
        else:
            ax.set_xlabel(f'Component 1', fontsize=12)
            ax.set_ylabel(f'Component 2', fontsize=12)
    
    ax.set_title(f'{method_name} Visualization of {cluster_column}', fontsize=14)
    ax.grid(alpha=0.3)
    
    # Export reduced dimension data if requested
    if export_data:
        # Use default filename if export_path is not provided
        if export_path is None:
            export_path = f"{method.lower()}_reduced_data_{cluster_column}.csv"
        
        try:
            # Create a DataFrame with the reduced data and cluster labels
            reduced_data_df = pd.DataFrame(X_reduced, columns=[f'Component_{i+1}' for i in range(n_components)])
            reduced_data_df[cluster_column] = labels
            
            # If the original data has an index, preserve it
            if hasattr(df, 'index') and not df.index.equals(pd.RangeIndex(len(df))):
                reduced_data_df.index = df.index
            
            # Save to CSV
            reduced_data_df.to_csv(export_path)
            logger.info(f"Exported reduced dimension data to {export_path}")
        except Exception as e:
            logger.error(f"Failed to export reduced dimension data: {e}")
    
    return fig


# Keep the original function for backward compatibility
def plot_pca_clusters(df: pd.DataFrame, feature_columns: List[str], 
                     cluster_column: str, figsize_config: Any = None,
                     standardize: bool = True, n_components: int = 2,
                     alpha: float = 0.7, export_data: bool = False,
                     export_path: str = None) -> plt.Figure:
    """
    Plot clusters in 2D PCA space for visualization (legacy function).
    
    This function is maintained for backward compatibility.
    New code should use plot_dimensionality_reduction() instead.
    
    See plot_dimensionality_reduction() for detailed documentation.
    
    Parameters:
    -----------
    export_data : bool, optional
        Whether to export the reduced dimension data to a CSV file, by default False
    export_path : str, optional
        Path to save the CSV file, by default None
    """
    logger.info("Using legacy plot_pca_clusters function. Consider using plot_dimensionality_reduction instead.")
    return plot_dimensionality_reduction(
        df=df,
        feature_columns=feature_columns,
        cluster_column=cluster_column,
        figsize_config=figsize_config,
        standardize=standardize,
        n_components=n_components,
        alpha=alpha,
        method='pca',
        export_data=export_data,
        export_path=export_path
    )

def plot_cluster_distribution(df: pd.DataFrame, cluster_columns: List[str], 
                             figsize_config: Optional[Any] = None,
                             export_data: bool = False, export_path: str = None) -> plt.Figure:
    """
    Plot distribution of clusters across different methods.
    
    This visualization shows the number of sites assigned to each cluster, allowing
    comparison of cluster sizes across different clustering methods. It helps identify
    imbalanced clusters and understand how sites are distributed.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments from multiple methods
    cluster_columns : List[str]
        List of columns containing cluster assignments from different methods
    figsize_config : Optional[Any], optional
        Configuration for figure size, by default None.
        Can be a tuple (width, height) or a dictionary with 'default_figsize' key.
    export_data : bool, optional
        Whether to export the cluster distribution data to a CSV file, by default False
    export_path : str, optional
        Path to save the CSV file, by default None.
        If None and export_data is True, will use a default filename.
        
    Returns
    -------
    plt.Figure
        Figure object containing the cluster distribution plot
    """
    # Handle figsize properly
    if figsize_config:
        if isinstance(figsize_config, dict) and 'default_figsize' in figsize_config:
            try:
                # Calculate width based on number of columns
                height = float(figsize_config['default_figsize'][1])
                width = float(figsize_config['default_figsize'][0]) * (len(cluster_columns) / 2)
                figsize = (width, height)
            except (ValueError, TypeError, IndexError):
                # Fallback to default
                figsize = (5 * len(cluster_columns), 6)
        else:
            figsize = (5 * len(cluster_columns), 6)
    else:
        figsize = (5 * len(cluster_columns), 6)
    
    #----------------------------------------------------------------------------------------#
    # Create subplot grid for multiple cluster columns
    #----------------------------------------------------------------------------------------#
    fig, axes = plt.subplots(1, len(cluster_columns), figsize=figsize)
    
    # Handle single cluster column case (ensure axes is iterable)
    if len(cluster_columns) == 1:
        axes = [axes]
    
    #----------------------------------------------------------------------------------------#
    # Create bar chart for each clustering method
    #----------------------------------------------------------------------------------------#
    for ax, col in zip(axes, cluster_columns):
        # Skip if column not in dataframe
        if col not in df.columns:
            ax.text(0.5, 0.5, f"Column {col} not found", 
                   ha='center', va='center', transform=ax.transAxes)
            continue
            
        # Get cluster counts
        cluster_counts = df[col].value_counts().sort_index()
        
        # Handle noise cluster (-1) by renaming it
        if -1 in cluster_counts.index:
            cluster_counts = cluster_counts.rename(index={-1: 'Noise'})
        
        # Create bar plot
        bars = ax.bar(range(len(cluster_counts)), cluster_counts.values)
        
        # Set x-axis labels
        ax.set_xticks(range(len(cluster_counts)))
        ax.set_xticklabels(cluster_counts.index, rotation=45)
        
        # Set labels and title
        ax.set_xlabel('Cluster')
        ax.set_ylabel('Number of Sites')
        ax.set_title(f'Distribution: {col}')
        
        # Add value labels on bars
        for bar, count in zip(bars, cluster_counts.values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01*max(cluster_counts),
                   f'{count}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Export distribution data if requested
    if export_data:
        if export_path is None:
            export_path = "cluster_distribution.csv"
        
        try:
            # Create a summary DataFrame
            distribution_data = {}
            for col in cluster_columns:
                if col in df.columns:
                    counts = df[col].value_counts().sort_index()
                    # Handle noise cluster
                    if -1 in counts.index:
                        counts = counts.rename(index={-1: 'Noise'})
                    distribution_data[col] = counts
            
            # Convert to DataFrame and save
            dist_df = pd.DataFrame(distribution_data).fillna(0).astype(int)
            dist_df.to_csv(export_path)
            logger.info(f"Exported cluster distribution data to {export_path}")
        except Exception as e:
            logger.error(f"Failed to export cluster distribution data: {e}")
    
    return fig

# REMOVED: plot_feature_importance function removed as per user request

def plot_cluster_comparison(df: pd.DataFrame, cluster_columns: List[str], 
                           figsize_config: Optional[Any] = None,
                           export_data: bool = False, export_path: str = None) -> plt.Figure:
    """
    Create a comparison matrix showing cluster assignment overlap between methods.
    
    This visualization helps understand how different clustering methods agree or
    disagree on cluster assignments. High values on the diagonal indicate good
    agreement between methods.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments from multiple methods
    cluster_columns : List[str]
        List of columns containing cluster assignments from different methods
    figsize_config : Optional[Any], optional
        Configuration for figure size, by default None.
    export_data : bool, optional
        Whether to export the comparison data to a CSV file, by default False
    export_path : str, optional
        Path to save the CSV file, by default None.
        
    Returns
    -------
    plt.Figure
        Figure object containing the cluster comparison heatmap
    """
    # Handle figsize properly
    if figsize_config and isinstance(figsize_config, dict) and 'default_figsize' in figsize_config:
        try:
            figsize = tuple(float(x) for x in figsize_config['default_figsize'])
        except (ValueError, TypeError):
            figsize = (10, 8)
    else:
        figsize = (10, 8)
    
    # Filter to only existing columns
    existing_columns = [col for col in cluster_columns if col in df.columns]
    
    if len(existing_columns) < 2:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Need at least 2 clustering columns for comparison", 
               ha='center', va='center', transform=ax.transAxes)
        return fig
    
    #----------------------------------------------------------------------------------------#
    # Calculate cluster overlap/agreement between methods
    #----------------------------------------------------------------------------------------#
    # For simplicity, we'll calculate the adjusted rand index between each pair
    from sklearn.metrics import adjusted_rand_score
    
    n_methods = len(existing_columns)
    comparison_matrix = np.ones((n_methods, n_methods))
    
    for i, col1 in enumerate(existing_columns):
        for j, col2 in enumerate(existing_columns):
            if i != j:
                try:
                    # Calculate adjusted rand index (measure of similarity)
                    ari = adjusted_rand_score(df[col1], df[col2])
                    comparison_matrix[i, j] = ari
                except Exception as e:
                    logger.warning(f"Error calculating ARI between {col1} and {col2}: {e}")
                    comparison_matrix[i, j] = 0
    
    #----------------------------------------------------------------------------------------#
    # Create heatmap
    #----------------------------------------------------------------------------------------#
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap with adjusted rand scores
    sns.heatmap(comparison_matrix, 
                xticklabels=existing_columns,
                yticklabels=existing_columns,
                annot=True, 
                cmap='RdYlBu_r',
                center=0,
                fmt='.3f',
                cbar_kws={'label': 'Adjusted Rand Index'})
    
    ax.set_title('Cluster Assignment Agreement Between Methods')
    ax.set_xlabel('Clustering Method')
    ax.set_ylabel('Clustering Method')
    
    plt.tight_layout()
    
    # Export comparison data if requested
    if export_data:
        if export_path is None:
            export_path = "cluster_comparison_matrix.csv"
        
        try:
            comparison_df = pd.DataFrame(comparison_matrix, 
                                       index=existing_columns, 
                                       columns=existing_columns)
            comparison_df.to_csv(export_path)
            logger.info(f"Exported cluster comparison data to {export_path}")
        except Exception as e:
            logger.error(f"Failed to export cluster comparison data: {e}")
    
    return fig