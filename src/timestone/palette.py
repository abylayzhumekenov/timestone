"""Shared palettes (no logic, pure data)."""
from __future__ import annotations

# Elevation in km (sea level = 0).
ELEVATION = [
    (-9.5, (4, 14, 36)),
    (-7.5, (8, 26, 60)),
    (-5.5, (15, 46, 90)),
    (-4.0, (24, 70, 118)),
    (-2.8, (36, 98, 144)),
    (-1.6, (58, 130, 164)),
    (-0.5, (104, 160, 182)),
    (-0.06, (152, 190, 196)),
    (0.02, (96, 138, 88)),
    (0.25, (112, 152, 94)),
    (0.8, (140, 164, 98)),
    (1.5, (170, 162, 100)),
    (2.4, (170, 140, 102)),
    (3.5, (156, 130, 112)),
    (4.6, (176, 168, 162)),
    (5.8, (220, 219, 216)),
    (7.8, (252, 252, 252)),
]

TEMPERATURE = [
    (-45, (30, 16, 84)),
    (-25, (44, 60, 150)),
    (-10, (66, 106, 196)),
    (-2, (140, 196, 236)),
    (4, (196, 228, 244)),
    (10, (226, 240, 222)),
    (16, (248, 224, 150)),
    (22, (246, 178, 92)),
    (28, (226, 108, 58)),
    (34, (170, 44, 32)),
    (45, (110, 12, 24)),
]

PRECIPITATION = [
    (0, (232, 222, 188)),
    (200, (214, 204, 140)),
    (500, (166, 190, 116)),
    (900, (104, 172, 118)),
    (1400, (52, 142, 134)),
    (2000, (26, 104, 158)),
    (3000, (24, 64, 146)),
    (4500, (46, 30, 128)),
]

# Log10 of timestone enrichment over background (1 = background).
TIMESTONE = [
    (0.0, (40, 34, 60)),
    (0.6, (72, 52, 118)),
    (1.2, (134, 62, 162)),
    (1.8, (208, 110, 188)),
    (2.4, (250, 196, 120)),
    (3.2, (255, 250, 214)),
]

PLATES = [
    (214, 93, 78), (86, 150, 214), (232, 178, 72), (110, 190, 130),
    (186, 116, 206), (238, 140, 170), (90, 196, 200), (196, 150, 102),
    (140, 150, 226), (170, 204, 92), (236, 120, 70), (100, 122, 160),
    (206, 92, 150), (72, 168, 142), (224, 200, 140), (150, 110, 190),
    (120, 170, 110), (220, 134, 110), (86, 118, 206), (204, 170, 196),
]

BIOME_NAMES = [
    "Ocean",
    "Ice sheet",
    "Tundra",
    "Boreal forest",
    "Temperate forest",
    "Temperate rainforest",
    "Mediterranean woodland",
    "Temperate grassland",
    "Cold semi-desert",
    "Hot desert",
    "Tropical savanna",
    "Tropical seasonal forest",
    "Tropical rainforest",
    "Alpine highland",
]

BIOME_COLORS = [
    (30, 62, 98),      # Ocean
    (238, 242, 246),   # Ice sheet
    (170, 180, 160),   # Tundra
    (58, 104, 82),     # Boreal forest
    (66, 132, 76),     # Temperate forest
    (30, 104, 72),     # Temperate rainforest
    (146, 152, 82),    # Mediterranean woodland
    (176, 172, 104),   # Temperate grassland
    (190, 168, 126),   # Cold semi-desert
    (222, 194, 130),   # Hot desert
    (182, 160, 76),    # Tropical savanna
    (92, 144, 62),     # Tropical seasonal forest
    (28, 116, 56),     # Tropical rainforest
    (158, 148, 138),   # Alpine highland
]
