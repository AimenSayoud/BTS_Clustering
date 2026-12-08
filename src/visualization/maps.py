import folium
from folium.plugins import HeatMap, MarkerCluster, Fullscreen
from folium import LayerControl
import pandas as pd
import numpy as np
import branca.colormap as cm
import logging

logger = logging.getLogger(__name__)

def sanitize_for_folium(value):
    """
    Convert NumPy and Pandas types to Python native types for Folium compatibility.
    
    Folium (and JavaScript) has limited support for NumPy and Pandas data types.
    This function converts these types to standard Python types to prevent errors
    when creating popups, tooltips, or other Folium components.
    
    Parameters
    ----------
    value : Any
        The value to sanitize, which could be a NumPy type, pandas NaN, or other data type
        
    Returns
    -------
    Any
        The sanitized value compatible with Folium/JavaScript
    """
    if isinstance(value, np.integer):
        return int(value)  # Convert NumPy integers to standard Python integers
    if isinstance(value, np.floating):
        return float(value)  # Convert NumPy floats to standard Python floats
    if isinstance(value, np.bool_):
        return bool(value)  # Convert NumPy booleans to standard Python booleans
    if pd.isna(value):  # Handle Pandas NA or NaN values
        return "N/A"  # Return a string for missing values
    return value  # Return other values unchanged

def create_cluster_map(df: pd.DataFrame, cluster_col: str, lat_col: str, lon_col: str, 
                       popup_cols: list = None, map_tiles: str = "CartoDB positron", 
                       marker_radius: int = 5, initial_zoom: int = 6) -> folium.Map:
    """
    Create an interactive map visualizing BTS sites colored by cluster assignment.
    
    This function generates a Folium map showing the geographical distribution of
    clusters, allowing for exploration of spatial patterns in the clustering results.
    Each point represents a BTS site, colored according to its cluster assignment.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments
    cluster_col : str
        Column name containing cluster labels
    lat_col : str
        Column name for latitude
    lon_col : str
        Column name for longitude
    popup_cols : list, optional
        List of column names to include in popups, by default None
    map_tiles : str, optional
        Background map tile source, by default "CartoDB positron"
    marker_radius : int, optional
        Radius of circle markers, by default 5
    initial_zoom : int, optional
        Initial zoom level of the map, by default 6
        
    Returns
    -------
    folium.Map
        Interactive Folium map with BTS sites colored by cluster
    """
    logger.info(f"Creating cluster map for '{cluster_col}' using coordinates '{lat_col}', '{lon_col}'.")
    
    # Validate input data
    if df.empty or not all(col in df.columns for col in [lat_col, lon_col, cluster_col]):
        logger.error("DataFrame is empty or missing required columns (latitude, longitude, cluster). Cannot create map.")
        return folium.Map(location=[0,0], zoom_start=2)  # Return an empty map as fallback

    # Drop rows with NaN in essential coordinate or cluster columns
    df_map = df.dropna(subset=[lat_col, lon_col, cluster_col])
    if df_map.empty:
        logger.warning(f"DataFrame became empty after dropping NaNs in {lat_col}, {lon_col}, or {cluster_col}. Cannot create map.")
        return folium.Map(location=[0,0], zoom_start=2)

    # Calculate map center based on mean coordinates
    map_center = [df_map[lat_col].mean(), df_map[lon_col].mean()]
    
    # Create base map
    m = folium.Map(location=map_center, zoom_start=initial_zoom, tiles=map_tiles)

    # Create a MarkerCluster layer to improve performance with many points
    marker_cluster_layer = MarkerCluster(name="Site Clusters").add_to(m)

    # Define color palette for clusters
    # These colors are chosen for good contrast and visibility
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'darkred',
              'lightred', 'beige', 'darkblue', 'darkgreen', 'cadetblue',
              'pink', 'lightblue', 'lightgreen', 'gray', 'black', 'lightgray']
    
    # Create feature groups for each cluster to allow toggling
    unique_clusters = sorted(df_map[cluster_col].unique())
    cluster_layers = {}

    # Process each cluster
    for cluster_val in unique_clusters:
        # Filter data for the current cluster
        cluster_df = df_map[df_map[cluster_col] == cluster_val]
        
        # Select color for this cluster (cycling through the color list if needed)
        # Special handling for DBSCAN noise points (-1)
        if cluster_val == -1:
            color = 'grey'  # Specific color for noise
            layer_name = "Noise Points (DBSCAN)"
        else:
            # Use modulo operator for color cycling if more clusters than colors
            color = colors[int(cluster_val) % len(colors)] if isinstance(cluster_val, (int, float)) and not pd.isna(cluster_val) else 'gray'
            layer_name = f'Cluster {cluster_val}'
        
        # Create a feature group for the current cluster
        fg = folium.FeatureGroup(name=layer_name, show=True)  # Show by default

        # Add each site in the cluster as a circle marker
        for i, row in cluster_df.iterrows():
            # Construct popup HTML with cluster and optional additional info
            popup_html = f"<b>Cluster:</b> {sanitize_for_folium(row[cluster_col])}<br>"
            if popup_cols:
                for col in popup_cols:
                    if col in row:  # Check if column exists
                        val = row[col]
                        popup_html += f"<b>{col}:</b> {sanitize_for_folium(val)}<br>"
            
            # Create IFrame for popup with dynamic height based on content
            iframe = folium.IFrame(popup_html, width=300, height=max(100, len(popup_cols or []) * 25 + 50))
            popup = folium.Popup(iframe, max_width=2650)
            
            # Create tooltip with basic information
            tooltip_text = f"Cluster: {sanitize_for_folium(row[cluster_col])}"

            # Add circle marker for this site
            folium.CircleMarker(
                location=[sanitize_for_folium(row[lat_col]), sanitize_for_folium(row[lon_col])],
                radius=marker_radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.7,
                popup=popup,
                tooltip=tooltip_text
            ).add_to(fg)  # Add to specific feature group
        
        # Store and add the feature group
        cluster_layers[layer_name] = fg
        fg.add_to(m)  # Add feature group to map

    # Add layer control if we have cluster layers
    if cluster_layers:
        folium.LayerControl(collapsed=False).add_to(m)
    
    # Add fullscreen control for better user experience
    Fullscreen().add_to(m)
    
    logger.info(f"Cluster map for '{cluster_col}' created successfully with {len(unique_clusters)} clusters.")
    return m


def create_performance_heatmap(df: pd.DataFrame, kpi_col: str, lat_col: str, lon_col: str, 
                               radius: int = 15, blur: int = 10, reverse_colormap: bool = False,
                               map_tiles: str = "CartoDB positron", initial_zoom: int = 6) -> folium.Map:
    """
    Create a heatmap showing the spatial distribution of a KPI value.
    
    This function generates a Folium heatmap that visualizes the intensity of a specific
    KPI across the geographic area. This helps identify hotspots or regions with
    particularly high or low values of the chosen metric.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with KPI values
    kpi_col : str
        Column name for the KPI to visualize
    lat_col : str
        Column name for latitude
    lon_col : str
        Column name for longitude
    radius : int, optional
        Radius of influence for each point in the heatmap, by default 15
    blur : int, optional
        Amount of blur in the heatmap, by default 10
    reverse_colormap : bool, optional
        Whether to reverse the colormap (for KPIs where lower is better), by default False
    map_tiles : str, optional
        Background map tile source, by default "CartoDB positron"
    initial_zoom : int, optional
        Initial zoom level of the map, by default 6
        
    Returns
    -------
    folium.Map
        Interactive Folium heatmap of the KPI values
    """
    logger.info(f"Creating performance heatmap for KPI: '{kpi_col}'.")
    
    # Validate input data
    if df.empty or not all(col in df.columns for col in [lat_col, lon_col, kpi_col]):
        logger.error("DataFrame is empty or missing required columns (latitude, longitude, KPI). Cannot create heatmap.")
        return folium.Map(location=[0,0], zoom_start=2)

    # Extract relevant columns and drop any rows with missing values
    df_kpi = df[[lat_col, lon_col, kpi_col]].copy()
    df_kpi.dropna(subset=[lat_col, lon_col, kpi_col], inplace=True)

    if df_kpi.empty:
        logger.warning(f"No valid data points for heatmap for KPI: {kpi_col} after dropping NA. Returning an empty map.")
        # Calculate map center or use a default location
        map_center = [df[lat_col].mean(), df[lon_col].mean()] if not df.empty and pd.notna(df[lat_col].mean()) and pd.notna(df[lon_col].mean()) else [28.0339, 1.6596]  # Default to Algeria center
        return folium.Map(location=map_center, zoom_start=initial_zoom, tiles=map_tiles)

    # Calculate map center
    map_center = [df_kpi[lat_col].mean(), df_kpi[lon_col].mean()]
    m = folium.Map(location=map_center, zoom_start=initial_zoom, tiles=map_tiles)

    # Prepare data for heatmap
    # Each point is [lat, lon, weight] where weight is the KPI value
    heat_data = [
        [
            sanitize_for_folium(row[lat_col]), 
            sanitize_for_folium(row[lon_col]), 
            sanitize_for_folium(row[kpi_col])  # KPI value as weight
        ] 
        for index, row in df_kpi.iterrows()
    ]
    
    if not heat_data:
        logger.warning(f"Heat data is empty for KPI: {kpi_col} after processing. Returning map without heatmap layer.")
        return m

    # Add heatmap layer
    HeatMap(heat_data, radius=radius, blur=blur).add_to(m)

    # Add a colormap legend if possible
    min_val, max_val = df_kpi[kpi_col].min(), df_kpi[kpi_col].max()
    
    # Ensure min_val and max_val are valid before creating colormap
    if pd.notna(min_val) and pd.notna(max_val) and min_val != max_val:
        try:
            # Choose colormap based on the nature of the KPI and reverse_colormap setting
            if reverse_colormap:  # For KPIs where lower is better (e.g., failure rates)
                colormap_choice = cm.linear.RdYlGn_09.scale(max_val, min_val)  # Red (high/bad) to Green (low/good)
            else:  # For KPIs where higher is better (e.g., availability)
                colormap_choice = cm.linear.YlGn_09  # Yellow (low) to Green (high)

            # Create and add colormap to the map
            colormap = colormap_choice.scale(min_val, max_val) if hasattr(colormap_choice, 'scale') else colormap_choice
            colormap.caption = f'{kpi_col} Levels'
            m.add_child(colormap)
        except Exception as e_cm:
            logger.warning(f"Could not create or add colormap for {kpi_col}: {e_cm}")

    # Add fullscreen control and layer control
    Fullscreen().add_to(m)
    LayerControl().add_to(m)
    
    logger.info(f"Performance heatmap for '{kpi_col}' created successfully.")
    return m


def create_multi_layer_map(df: pd.DataFrame, cluster_cols: list, kpi_cols_for_heatmap: list, 
                           lat_col: str, lon_col: str, 
                           popup_cols_config: dict = None,
                           heatmap_radius: int = 10, heatmap_blur: int = 7,
                           map_tiles: str = "CartoDB positron", initial_zoom: int = 6,
                           marker_radius: int = 5) -> folium.Map:
    """
    Create a comprehensive multi-layer map with both clusters and heatmaps.
    
    This function combines multiple visualization layers in a single interactive map,
    including:
    1. Cluster layers showing sites colored by cluster assignments
    2. Heatmap layers showing spatial distribution of KPIs
    
    Users can toggle layers on/off to explore different aspects of the data.
    
    Parameters
    ----------
    df : pd.DataFrame
        BTS data with cluster assignments and KPIs
    cluster_cols : list
        List of column names containing cluster assignments from different methods
    kpi_cols_for_heatmap : list
        List of KPI columns to include as heatmap layers
    lat_col : str
        Column name for latitude
    lon_col : str
        Column name for longitude
    popup_cols_config : dict, optional
        Configuration for popup columns, by default None
        Format: {"common": ["col1", "col2"], "cluster_specific": {"cluster_col": ["col3"]}}
    heatmap_radius : int, optional
        Radius for heatmap points, by default 10
    heatmap_blur : int, optional
        Blur factor for heatmaps, by default 7
    map_tiles : str, optional
        Background map tile source, by default "CartoDB positron"
    initial_zoom : int, optional
        Initial zoom level of the map, by default 6
    marker_radius : int, optional
        Radius of circle markers, by default 5
        
    Returns
    -------
    folium.Map
        Interactive Folium map with multiple layers
    """
    logger.info("Creating multi-layer map.")
    
    # Validate input data
    if df.empty or not all(col in df.columns for col in [lat_col, lon_col]):
        logger.error("DataFrame is empty or missing latitude/longitude columns. Cannot create multi-layer map.")
        return folium.Map(location=[0,0], zoom_start=2)

    # Make a copy and drop rows with missing coordinates
    df_map = df.copy()
    df_map.dropna(subset=[lat_col, lon_col], inplace=True)
    
    if df_map.empty:
        logger.warning(f"DataFrame became empty after dropping NaNs in {lat_col} or {lon_col}. Cannot create multi-layer map.")
        return folium.Map(location=[0,0], zoom_start=2)
        
    # Calculate map center
    map_center = [df_map[lat_col].mean(), df_map[lon_col].mean()]
    m = folium.Map(location=map_center, zoom_start=initial_zoom, tiles=map_tiles)

    # Extract popup column configuration
    common_popup_cols = popup_cols_config.get("common", []) if popup_cols_config else []
    cluster_specific_popup_cols = popup_cols_config.get("cluster_specific", {}) if popup_cols_config else {}

    # Define color palette for clusters
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'darkred',
              'lightred', 'beige', 'darkblue', 'darkgreen', 'cadetblue',
              'pink', 'lightblue', 'lightgreen', 'gray', 'black', 'lightgray']

    #----------------------------------------------------------------------------------------#
    # 1. Create Cluster Layers
    #----------------------------------------------------------------------------------------#
    for cluster_col_name in cluster_cols:
        if cluster_col_name not in df_map.columns:
            logger.warning(f"Cluster column '{cluster_col_name}' not found in DataFrame. Skipping this layer.")
            continue
        
        # Create main feature group for this clustering method
        # Show the first cluster group by default, hide others
        show_group = cluster_cols.index(cluster_col_name) == 0 
        main_cluster_fg = folium.FeatureGroup(name=f"{cluster_col_name} (Sites)", show=show_group)
        
        # Get unique cluster values
        unique_cluster_values = sorted(df_map[cluster_col_name].dropna().unique())

        # Process each cluster value
        for cluster_val in unique_cluster_values:
            # Filter data for this cluster
            cluster_df = df_map[df_map[cluster_col_name] == cluster_val]
            
            # Determine color for this cluster
            if cluster_val == -1:  # Special handling for DBSCAN noise
                color = 'grey'
                layer_name_suffix = "Noise Points"
            else:
                color = colors[int(cluster_val) % len(colors)] if isinstance(cluster_val, (int, float)) and not pd.isna(cluster_val) else 'gray'
                layer_name_suffix = f"Value {cluster_val}"
            
            # Add markers for each site in this cluster
            for i, row in cluster_df.iterrows():
                # Construct popup HTML
                popup_html = f"<b>{cluster_col_name}:</b> {sanitize_for_folium(row[cluster_col_name])}<br>"
                
                # Add common popup columns
                for p_col in common_popup_cols:
                    if p_col in row:
                        popup_html += f"<b>{p_col}:</b> {sanitize_for_folium(row[p_col])}<br>"
                
                # Add cluster-specific popup columns
                specific_cols = cluster_specific_popup_cols.get(cluster_col_name, [])
                for p_col in specific_cols:
                    if p_col in row:
                        popup_html += f"<b>{p_col}:</b> {sanitize_for_folium(row[p_col])}<br>"
                
                # Create IFrame with appropriate height for content
                current_popup_cols_count = len(common_popup_cols) + len(specific_cols) + 1
                iframe_height = max(100, current_popup_cols_count * 22 + 30)
                iframe = folium.IFrame(popup_html, width=300, height=iframe_height)
                popup = folium.Popup(iframe, max_width=2650)
                
                # Create tooltip with basic information
                tooltip_text = f"{cluster_col_name}: {sanitize_for_folium(row[cluster_col_name])}"

                # Add circle marker for this site
                folium.CircleMarker(
                    location=[sanitize_for_folium(row[lat_col]), sanitize_for_folium(row[lon_col])],
                    radius=marker_radius,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.7,
                    popup=popup,
                    tooltip=tooltip_text
                ).add_to(main_cluster_fg)
        
        # Add the feature group to the map
        main_cluster_fg.add_to(m)
        logger.info(f"Added cluster layer for '{cluster_col_name}'.")

    #----------------------------------------------------------------------------------------#
    # 2. Create KPI Heatmap Layers
    #----------------------------------------------------------------------------------------#
    for kpi_col in kpi_cols_for_heatmap:
        if kpi_col not in df_map.columns:
            logger.warning(f"KPI column '{kpi_col}' for heatmap not found. Skipping.")
            continue
        
        # Filter for rows with valid data for this KPI
        df_kpi_valid = df_map.dropna(subset=[lat_col, lon_col, kpi_col])
        if df_kpi_valid.empty:
            logger.warning(f"No valid data for heatmap for KPI '{kpi_col}' after NA drop. Skipping.")
            continue

        # Prepare heat data
        heat_data = [
            [sanitize_for_folium(row[lat_col]), sanitize_for_folium(row[lon_col]), sanitize_for_folium(row[kpi_col])]
            for _, row in df_kpi_valid.iterrows()
        ]
        
        if not heat_data:
            logger.warning(f"Heat data is empty for KPI '{kpi_col}' after processing. Skipping heatmap layer.")
            continue

        # Create a feature group for this heatmap (hidden by default)
        kpi_feature_group = folium.FeatureGroup(name=f"Heatmap: {kpi_col}", show=False)
        
        # Add heatmap to the feature group
        HeatMap(heat_data, radius=heatmap_radius, blur=heatmap_blur).add_to(kpi_feature_group)
        
        # Add the feature group to the map
        kpi_feature_group.add_to(m)
        logger.info(f"Added heatmap layer for '{kpi_col}'.")

    # Add controls to the map
    Fullscreen().add_to(m)  # Fullscreen control for better visualization
    LayerControl(collapsed=False).add_to(m)  # Layer control to toggle layers
    
    logger.info("Multi-layer map created successfully.")
    return m