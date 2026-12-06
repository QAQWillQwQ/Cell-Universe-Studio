"""Small settings snapshot for CSV discovery before any image reader is loaded."""

DATASET_SETTINGS_KEY = "dataset_gallery/items_v1"
RECENT_CSV_SETTINGS_KEY = "initial_state/recent_gt_csv_sources"
RECENT_TIFF_SETTINGS_KEY = "initial_state/recent_tiff_sources"


class SettingsSnapshot(dict):
    def value(self, key, default=None):
        return self.get(key, default)


def csv_source_settings(settings):
    keys = (DATASET_SETTINGS_KEY, RECENT_CSV_SETTINGS_KEY, RECENT_TIFF_SETTINGS_KEY)
    return SettingsSnapshot({key: settings.value(key) for key in keys})
