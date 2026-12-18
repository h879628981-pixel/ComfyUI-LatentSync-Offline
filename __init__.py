"""LatentSync 1.6 offline adapter. Imports stay light for node discovery."""
from .nodes import LatentSyncLoader, LatentSyncSampler
NODE_CLASS_MAPPINGS = {"LatentSyncLoader": LatentSyncLoader, "LatentSyncSampler": LatentSyncSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"LatentSyncLoader": "LatentSync 1.6 Loader", "LatentSyncSampler": "LatentSync 1.6 Lip Sync"}
