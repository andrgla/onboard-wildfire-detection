"""Bakkestasjoner og relésatellitter for linksim.py. Breddegrad og lengdegrad i grader.

S2_CORE: Sentinel-2s X-bånd-kjernestasjoner (Svalbard, Matera, Maspalomas; ESA, «Sentinel-2 Data Flow», esa_s2_dataflow).
KSAT: hele KSAT-nettet, kopiert uendret fra Israels SatelliteGroupCNT/BasicSimulator/GroundSegment.py
(md5 284bd4a66b94c7dfeafb6ae1f98df957). Brukes som beste tilfelle for "send alt rått".
EDRS_LON: EDRS-A og EDRS-C, geostasjonære laserreléer (lengdegrad, grader øst).
"""

S2_CORE = [["Svalbard (SvalSat)", 78.23, 15.39],
           ["Matera, Italy", 40.65, 16.70],
           ["Maspalomas, Canary Islands, Spain", 27.76, -15.63]]

EDRS_LON = {"EDRS-A": 9.0, "EDRS-C": 31.0}


# ID,                   Latitude,    Longitude
KSAT=[["Troll, Antarctic",                  -72.01,     2.53],
["Cordoba, Argentina (partner station)",    -32.09,     -63.79],
["Tolhuin, Argentina (partner station)",   -54.51,  -67.19],
["Inuvik, Northwest Territories, Canada",   68.36,  -133.72],
["Punta Arenas, Chile",                     -53.16,     -70.90],
["Nemea, Greece",                           37.82,  22.66],
["Nuuk, Greenland",                         64.17,  -51.73],
["Bangalore, India (partner station)",      12.97,  77.59],
["Tokyo, Japan",                            35.68,  139.75],
["Mauritius",                               -20.27,     57.57],
["Awarua, New Zealand",                     -46.50,     168.36],
["Svalbard, Norway",                        78.33, 15.99],
["Tromsø, Norway",                          69.64,  18.95],
["Vardø, Norway",                           70.33,  30.96],
["Panama",                                  8.55,   -81.13],
["Azores, Portugal (partner station)",      37.80,  -25.47],
["Singapore",                               1.34,   103.83],
["Hartebeesthoek, South Africa",            -25.63,     28.08],
["Puertollano, Spain",                      38.68,  -4.11],
["Dubai, United Arab Emirates",             25.07,  55.18],
["Fairbanks, Alaska, US",               64.83,  -147.711],
["Los Angeles, California, US",         34.05,  -118.24],
["Hawaii, US",                      19.58,  -155.42],
["Maspalomas, Canary Islands, Spain",       27.76,  -15.58],
["Jeju, South Korea",               33.38,      126.53],
["Mingenew, Australia",             -29.11, 115.44]
]
