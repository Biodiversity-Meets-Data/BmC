from bmc.cube.spatiotemporal.vector import vectorCube
from bmc.datasource.wfs.interface import fetch_wfs # this requires an existing wfs function
import geopandas as gpd
from typing import Dict, Any, Optional
import logging


class deimsCube(vectorCube):
    """
    Vector cube implementation for fetching LTER Europe Formal Sites from DEIMS.org using its GeoServer.
    """

    # DEIMS defaults; both can be overridden via sources.deims in the recipe
    DEFAULT_WFS_URL = "https://deims.org/geoserver/deims/ows"
    DEFAULT_TYPE_NAME = "deims:lter_eu_formal"

    def resolve_target_grid(
        self,
        spatial_cfg: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ) -> str:
        grid_base = spatial_cfg.get("target_grid", "EEA")
        resolution = spatial_cfg.get("target_resolution", "1km")
        constructed_key = f"{grid_base}_{resolution}"
        if constructed_key in self.GRID_REGISTRY:
            return constructed_key
        # Fallback to EEA_1km
        return "EEA_1km"

    def fetch_data(
        self,
        recipe: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        **kwargs
    ) -> gpd.GeoDataFrame:
        deims_cfg = recipe.get("sources", {}).get("deims", {})
        spatial_cfg = recipe.get("spatial", {})

        wfs_url = deims_cfg.get("wfs_url", self.DEFAULT_WFS_URL)
        type_name = deims_cfg.get("type_name", self.DEFAULT_TYPE_NAME)

        bbox = None
        if spatial_cfg.get("use_bbox", False) and "bbox" in spatial_cfg:
            bbox_cfg = spatial_cfg["bbox"]
            bbox = (
                bbox_cfg["long_min"], bbox_cfg["lat_min"],
                bbox_cfg["long_max"], bbox_cfg["lat_max"],
            )

        gdf = fetch_wfs(
            wfs_url=wfs_url,
            type_name=type_name,
            bbox=bbox,
            logger=logger,
        )

        if gdf.empty:
            raise ValueError(f"No features returned from DEIMS WFS ({wfs_url}, '{type_name}').")

        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")

        return gdf