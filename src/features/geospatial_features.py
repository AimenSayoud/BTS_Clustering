import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

def _compute_haversine_matrix_vectorized(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    Compute haversine distance matrix using vectorized operations.
    Much faster than nested loops for large datasets.
    
    Parameters
    ----------
    lons : np.ndarray
        Array of longitudes
    lats : np.ndarray  
        Array of latitudes
        
    Returns
    -------
    np.ndarray
        Distance matrix where element [i,j] is distance between points i and j
    """
    # Convert to radians
    lons_rad = np.radians(lons)
    lats_rad = np.radians(lats)
    
    # Create broadcast-compatible arrays
    lons1 = lons_rad[:, np.newaxis]  # Shape: (n, 1)
    lats1 = lats_rad[:, np.newaxis]  # Shape: (n, 1)
    lons2 = lons_rad[np.newaxis, :]  # Shape: (1, n)
    lats2 = lats_rad[np.newaxis, :]  # Shape: (1, n)
    
    # Vectorized Haversine calculation
    dlon = lons2 - lons1
    dlat = lats2 - lats1
    
    a = np.sin(dlat/2)**2 + np.cos(lats1) * np.cos(lats2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))  # Clip to handle numerical errors
    
    # Earth's radius in km
    R = 6371.0
    distances = R * c
    
    return distances

def _calculate_spatial_outliers_vectorized(values: np.ndarray, distance_matrix: np.ndarray, 
                                         radius_km: float) -> np.ndarray:
    """
    Calculate spatial outlier z-scores using vectorized operations.
    
    Parameters
    ----------
    values : np.ndarray
        Performance metric values
    distance_matrix : np.ndarray
        Pre-computed distance matrix
    radius_km : float
        Neighborhood radius in kilometers
        
    Returns
    -------
    np.ndarray
        Array of z-scores indicating spatial outlier status
    """
    n_sites = len(values)
    outlier_scores = np.zeros(n_sites)
    
    # Create neighbor mask (within radius, excluding self)
    neighbor_mask = (distance_matrix < radius_km) & (distance_matrix > 0)
    
    for i in range(n_sites):
        neighbors = neighbor_mask[i]
        
        if np.any(neighbors):
            neighbor_values = values[neighbors]
            neighbor_mean = np.mean(neighbor_values)
            neighbor_std = np.std(neighbor_values) + 1e-6  # Avoid division by zero
            outlier_scores[i] = (values[i] - neighbor_mean) / neighbor_std
        else:
            outlier_scores[i] = 0  # No neighbors found
    
    return outlier_scores

def haversine_distance(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Calculate the great circle distance between two points in kilometers using the Haversine formula.
    
    The Haversine formula determines the shortest distance between two points on a sphere,
    specifically the Earth, given their longitudes and latitudes. This calculation accounts
    for the Earth's curvature, providing more accurate distances than Euclidean distance
    for geographical applications.
    
    Mathematical formula:
    a = sin²(Δlat/2) + cos(lat1) * cos(lat2) * sin²(Δlon/2)
    c = 2 * atan2(√a, √(1-a))
    d = R * c
    
    Where:
    - Δlat is the difference in latitude in radians
    - Δlon is the difference in longitude in radians
    - R is the Earth's radius (approximately 6,371 km)
    
    Parameters
    ----------
    lon1 : float
        Longitude of first point in decimal degrees
    lat1 : float
        Latitude of first point in decimal degrees
    lon2 : float
        Longitude of second point in decimal degrees
    lat2 : float
        Latitude of second point in decimal degrees
        
    Returns
    -------
    float
        Distance in kilometers
    """
    # Convert decimal degrees to radians
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    
    # Haversine formula components
    dlon = lon2 - lon1  # Longitude difference
    dlat = lat2 - lat1  # Latitude difference
    
    # a = sin²(Δlat/2) + cos(lat1) * cos(lat2) * sin²(Δlon/2)
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    
    # c = 2 * atan2(√a, √(1-a))
    c = 2 * np.arcsin(np.sqrt(a))
    
    # d = R * c, where R is Earth's radius in kilometers
    r = 6371  # Earth's radius in kilometers
    return c * r

def create_spatial_features(df: pd.DataFrame, 
                           lat_col: str = 'LATITUDE', 
                           lon_col: str = 'LONGITUDE',
                           k_neighbors: List[int] = [1, 3, 5],
                           radius_km: List[float] = None,
                           radius_km_list: List[float] = None) -> pd.DataFrame:
    """
    Create geospatial features from BTS coordinates using Haversine distance.
    
    This function generates a variety of spatial features based on the geographic
    distribution of BTS sites, including:
    1. Distance-based features (average distance to k nearest neighbors)
    2. Density-based features (number of neighbors within specific radii)
    3. Categorical features (density classification)
    
    These features help capture the spatial context of each BTS site, which can be
    crucial for understanding coverage patterns, network density, and potential
    interference issues.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data with coordinates
    lat_col : str, optional
        Column name for latitude, by default 'LATITUDE'
    lon_col : str, optional
        Column name for longitude, by default 'LONGITUDE'
    k_neighbors : List[int], optional
        List of k values for nearest neighbor features, by default [1, 3, 5]
    radius_km : List[float], optional
        List of radius values (km) for density features, by default [1, 5, 10]
    radius_km_list : List[float], optional
        Alternative name for radius_km, for backward compatibility
        
    Returns
    -------
    pd.DataFrame
        BTS data with added spatial features
    """
    # Set effective radius list from either parameter (for backward compatibility)
    effective_radius_km = radius_km if radius_km is not None else radius_km_list
    if effective_radius_km is None:
        effective_radius_km = [1, 5, 10]  # Default radii in kilometers
        
    df_features = df.copy()
    
    # Check if coordinate columns are available
    if lon_col not in df.columns or lat_col not in df.columns:
        logger.warning(f"Coordinate columns {lon_col} and {lat_col} not found. Cannot create spatial features.")
        return df_features
    
    # Extract coordinates
    lons = df_features[lon_col].values
    lats = df_features[lat_col].values
    
    # Calculate pairwise distances using Haversine
    n = len(lats)
    logger.info(f"Calculating Haversine distances for {n} sites...")
    
    # Initialize distance matrix
    distances = np.zeros((n, n))
    
    # Performance warning for large datasets
    if n > 5000:
        logger.warning(f"Large dataset detected ({n} sites). Distance calculation may take a while.")
    
    #----------------------------------------------------------------------------------------#
    # Calculate all pairwise distances between BTS sites
    #----------------------------------------------------------------------------------------#
    # This is an O(n²) operation, but necessary for spatial feature creation
    for i in range(n):
        # Log progress for large datasets
        if i % 500 == 0 and i > 0:
            logger.info(f"Processed {i}/{n} sites...")
        
        # Calculate distances from site i to all other sites j
        for j in range(i+1, n):
            # Haversine distance between sites i and j
            distances[i, j] = haversine_distance(lons[i], lats[i], lons[j], lats[j])
            distances[j, i] = distances[i, j]  # Mirror the matrix (symmetric)
    
    logger.info("Distance calculation complete")
    
    #----------------------------------------------------------------------------------------#
    # Create nearest neighbor features
    #----------------------------------------------------------------------------------------#
    # These features capture the local density around each site
    for k in k_neighbors:
        # Sort distances and get k-nearest (excluding self at index 0 which has distance 0)
        k_nearest = np.sort(distances, axis=1)[:, 1:k+1]
        
        # Average distance to k nearest neighbors
        # This indicates how isolated or densely packed a site is
        df_features[f'avg_dist_to_{k}_nearest_km'] = np.mean(k_nearest, axis=1)
        logger.info(f"Created average distance to {k} nearest neighbors feature")
    
    #----------------------------------------------------------------------------------------#
    # Calculate site density (number of neighbors within radius)
    #----------------------------------------------------------------------------------------#
    # These features count how many other sites are within specific distances
    for radius in effective_radius_km:
        # Count sites within radius (excluding self)
        neighbors_in_radius = (distances < radius).sum(axis=1) - 1
        df_features[f'neighbors_within_{radius}km'] = neighbors_in_radius
        logger.info(f"Created number of neighbors within {radius}km feature")
    
    #----------------------------------------------------------------------------------------#
    # Classify sites based on density
    #----------------------------------------------------------------------------------------#
    # Create categorical features based on site density
    if 'neighbors_within_5km' in df_features.columns:
        # Define density categories based on number of neighbors within 5km
        conditions = [
            df_features['neighbors_within_5km'] >= 10,  # Dense urban
            df_features['neighbors_within_5km'] >= 5,   # Urban
            df_features['neighbors_within_5km'] >= 2,   # Suburban
            df_features['neighbors_within_5km'] >= 0    # Rural
        ]
        choices = ['Dense Urban', 'Urban', 'Suburban', 'Rural']
        df_features['density_category'] = np.select(conditions, choices, default='Unknown')
        
        # Create dummy variables for clustering algorithms that require numerical inputs
        df_features['is_dense_urban'] = (df_features['density_category'] == 'Dense Urban').astype(int)
        df_features['is_urban'] = (df_features['density_category'] == 'Urban').astype(int)
        df_features['is_suburban'] = (df_features['density_category'] == 'Suburban').astype(int)
        df_features['is_rural'] = (df_features['density_category'] == 'Rural').astype(int)
        
        logger.info("Created density category features")
    
    return df_features

def calculate_spatial_outliers(df: pd.DataFrame, 
                             lat_col: str = 'LATITUDE', 
                             lon_col: str = 'LONGITUDE',
                             perf_columns: Optional[List[str]] = None,
                             radius_km: float = 5.0) -> pd.DataFrame:
    """
    Calculate spatial outlier scores for BTS sites.
    
    This function identifies sites that have unusual KPI values compared to their
    geographical neighbors. A site is considered a spatial outlier if its KPI value
    differs significantly from the KPIs of neighboring sites within a specified radius.
    
    The outlier detection is based on a local z-score approach:
    1. For each site, identify its neighbors within the radius
    2. Calculate the mean and standard deviation of KPI values in the neighborhood
    3. Compute a z-score for the site's KPI relative to its neighborhood
    4. Flag sites with high absolute z-scores as spatial outliers
    
    This helps identify anomalous network performance that may be localized to
    specific geographic areas.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data with coordinates and performance metrics
    lat_col : str, optional
        Column name for latitude, by default 'LATITUDE'
    lon_col : str, optional
        Column name for longitude, by default 'LONGITUDE'
    perf_columns : Optional[List[str]], optional
        List of performance columns to analyze, by default None
    radius_km : float, optional
        Radius for local neighborhood in kilometers, by default 5.0
        
    Returns
    -------
    pd.DataFrame
        BTS data with added spatial outlier scores
    """
    df_features = df.copy()
    
    # Check if coordinates are available
    if lon_col not in df.columns or lat_col not in df.columns:
        logger.warning(f"Coordinate columns {lon_col} and {lat_col} not found. Cannot calculate spatial outliers.")
        return df_features
    
    # Define performance columns for outlier detection if not provided
    if perf_columns is None:
        # Default performance columns to analyze
        perf_columns = [
            'Cell Availability_Sys',  # Availability
            'RRC Failure rate',       # Connection failures
            'E-RAB Setup Failure rate', # Bearer setup failures
            'Call Drop Rate (All)(%)',  # Call drops
            'RACH_Success_Rate(%)'      # Random access success
        ]
    
    # Filter to only include columns that exist in the dataframe
    perf_columns = [col for col in perf_columns if col in df_features.columns]
    
    if not perf_columns:
        logger.warning("No performance columns found for spatial outlier detection.")
        return df_features
    
    logger.info(f"Calculating spatial outliers for {len(perf_columns)} performance metrics")
    
    # Extract coordinates
    lons = df_features[lon_col].values
    lats = df_features[lat_col].values
    coords = np.column_stack((lons, lats))
    
    #----------------------------------------------------------------------------------------#
    # Calculate outlier scores for each performance metric (OPTIMIZED VERSION)
    #----------------------------------------------------------------------------------------#
    
    # Pre-compute distance matrix once (vectorized Haversine)
    logger.info("Computing distance matrix for spatial outlier analysis...")
    distance_matrix = _compute_haversine_matrix_vectorized(lons, lats)
    
    for col in perf_columns:
        # Get values for the current metric
        values = df_features[col].values
        
        # Vectorized outlier score calculation
        outlier_scores = _calculate_spatial_outliers_vectorized(
            values, distance_matrix, radius_km
        )
        
        # Add outlier score to dataframe
        df_features[f'{col}_spatial_zscore'] = outlier_scores
        
        # Add binary flag for significant outliers (|z-score| > 2)
        # This threshold corresponds to roughly the 95% confidence interval
        df_features[f'{col}_spatial_outlier'] = (np.abs(outlier_scores) > 2).astype(int)
        
        # Count outliers
        outlier_count = df_features[f'{col}_spatial_outlier'].sum()
        logger.info(f"Identified {outlier_count} spatial outliers for {col} (z-score > 2)")
    
    #----------------------------------------------------------------------------------------#
    # Create composite spatial outlier score
    #----------------------------------------------------------------------------------------#
    # This combines outlier scores across multiple metrics
    if len(perf_columns) > 0:
        # Get columns containing spatial z-scores
        zscore_columns = [f'{col}_spatial_zscore' for col in perf_columns 
                         if f'{col}_spatial_zscore' in df_features.columns]
        
        if zscore_columns:
            # Take absolute values and average across metrics
            # This gives an overall measure of how unusual a site is
            df_features['composite_spatial_outlier_score'] = df_features[zscore_columns].abs().mean(axis=1)
            logger.info("Created composite spatial outlier score")
    
    return df_features