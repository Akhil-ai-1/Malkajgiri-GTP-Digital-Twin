"""
malkajgiri_network_config.py (Version 1.1)
Shared spatial network, fleet profiles, corridor speed model, stream-segregated
facility capacities, and documented assumptions register for Medchal-Malkajgiri.
"""

import pandas as pd

MALKAJGIRI_NODES = {
    "MKG": {
        "name": "Malkajgiri Central Market Hub", "mandal": "Malkajgiri", "zone": "Market Zone",
        "x": 16.5, "y": 8.6, "signal_s": 32, "bin_capacity_t": 14.0, "fill_pct": 84.0,
        "fill_rate": 13.5, "organic": 0.78, "ewaste": 0.05, "toxic_bio": 0.08, "contamination": 0.24,
    },
    "ALW": {
        "name": "Alwal Cantonment & Bazaar Cluster", "mandal": "Alwal", "zone": "Market Zone",
        "x": 14.2, "y": 13.4, "signal_s": 24, "bin_capacity_t": 11.0, "fill_pct": 76.0,
        "fill_rate": 11.0, "organic": 0.72, "ewaste": 0.08, "toxic_bio": 0.07, "contamination": 0.19,
    },
    "BAL": {
        "name": "Balanagar Industrial Estate (IDA)", "mandal": "Balanagar", "zone": "Industry Zone",
        "x": 10.6, "y": 9.8, "signal_s": 36, "bin_capacity_t": 22.0, "fill_pct": 81.0,
        "fill_rate": 9.8, "organic": 0.14, "ewaste": 0.18, "toxic_bio": 0.76, "contamination": 0.28,
    },
    "QTB": {
        "name": "Qutballapur Manufacturing & Jeedimetla Belt", "mandal": "Qutballapur", "zone": "Industry Zone",
        "x": 11.2, "y": 14.2, "signal_s": 30, "bin_capacity_t": 20.0, "fill_pct": 74.0,
        "fill_rate": 8.9, "organic": 0.16, "ewaste": 0.15, "toxic_bio": 0.68, "contamination": 0.22,
    },
    "DND": {
        "name": "Dundigal-Gandimaisamma Aero-Industrial Park", "mandal": "Dundigal Gandimaisamma", "zone": "Industry Zone",
        "x": 8.4, "y": 20.5, "signal_s": 18, "bin_capacity_t": 16.0, "fill_pct": 62.0,
        "fill_rate": 6.8, "organic": 0.18, "ewaste": 0.22, "toxic_bio": 0.48, "contamination": 0.14,
    },
    "MED": {
        "name": "Medchal District HQ & NH-44 Freight Hub", "mandal": "Medchal", "zone": "Industry Zone",
        "x": 13.6, "y": 23.8, "signal_s": 22, "bin_capacity_t": 18.0, "fill_pct": 69.0,
        "fill_rate": 7.5, "organic": 0.25, "ewaste": 0.14, "toxic_bio": 0.52, "contamination": 0.18,
    },
    "KKP": {
        "name": "Kukatpally IT & Cyber-Hardware Hub", "mandal": "Kukatpally", "zone": "IT Zone",
        "x": 7.6, "y": 10.6, "signal_s": 38, "bin_capacity_t": 15.0, "fill_pct": 79.0,
        "fill_rate": 10.2, "organic": 0.22, "ewaste": 0.54, "toxic_bio": 0.12, "contamination": 0.16,
    },
    "BCH": {
        "name": "Bachupally Tech-Campus & E-Waste Cluster", "mandal": "Bachupally", "zone": "IT Zone",
        "x": 5.6, "y": 15.4, "signal_s": 24, "bin_capacity_t": 13.0, "fill_pct": 71.0,
        "fill_rate": 8.4, "organic": 0.24, "ewaste": 0.49, "toxic_bio": 0.10, "contamination": 0.13,
    },
    "KPR": {
        "name": "Kapra ECIL Electronics & R&D Tech Zone", "mandal": "Kapra", "zone": "Tech Zone",
        "x": 19.6, "y": 11.8, "signal_s": 26, "bin_capacity_t": 14.5, "fill_pct": 73.0,
        "fill_rate": 8.6, "organic": 0.26, "ewaste": 0.42, "toxic_bio": 0.18, "contamination": 0.15,
    },
    "SHM": {
        "name": "Shamirpet Genome Valley & Biotech Tech Zone", "mandal": "Shamirpet", "zone": "Tech Zone",
        "x": 20.4, "y": 20.6, "signal_s": 16, "bin_capacity_t": 15.0, "fill_pct": 64.0,
        "fill_rate": 6.5, "organic": 0.28, "ewaste": 0.34, "toxic_bio": 0.26, "contamination": 0.12,
    },
    "UPL": {
        "name": "Uppal Multi-Specialty Medical & Transit Hub", "mandal": "Uppal", "zone": "Hospital Area",
        "x": 17.8, "y": 4.4, "signal_s": 35, "bin_capacity_t": 12.5, "fill_pct": 82.0,
        "fill_rate": 11.4, "organic": 0.36, "ewaste": 0.08, "toxic_bio": 0.74, "contamination": 0.21,
    },
    "MDP": {
        "name": "Medipally Clinical & Pharma Care Belt", "mandal": "Medipally", "zone": "Hospital Area",
        "x": 20.8, "y": 6.2, "signal_s": 26, "bin_capacity_t": 11.5, "fill_pct": 75.0,
        "fill_rate": 9.5, "organic": 0.38, "ewaste": 0.09, "toxic_bio": 0.66, "contamination": 0.17,
    },
    "GHK": {
        "name": "Ghatkesar Bio-WtE & Biogas Power Plant (Modelled Hub)", "mandal": "Ghatkesar", "zone": "Recovery Hub (Bio-WtE)",
        "x": 28.4, "y": 8.4, "signal_s": 14, "bin_capacity_t": 60.0, "fill_pct": 38.0,
        "fill_rate": 2.0, "organic": 0.85, "ewaste": 0.02, "toxic_bio": 0.05, "contamination": 0.05,
    },
    "KSR": {
        "name": "Keesara E-Waste MRF & Segregated Containment Facility (Modelled Hub)", "mandal": "Keesara", "zone": "Recovery Hub (E-Waste & HazMat)",
        "x": 26.8, "y": 14.8, "signal_s": 15, "bin_capacity_t": 55.0, "fill_pct": 42.0,
        "fill_rate": 2.2, "organic": 0.08, "ewaste": 0.65, "toxic_bio": 0.55, "contamination": 0.06,
    },
}

# Strictly segregated stream capacities (no cross-stream mixing permitted)
FACILITY_STREAM_CAPS_T = {
    "GHK_BIO_WTE": 60.0,       # Wet organic / Bio-WtE stream only (Ghatkesar)
    "KSR_EWASTE_MRF": 35.0,    # Dry E-Waste & Tech MRF bay only (Keesara Wing A)
    "KSR_HAZMAT_BAY": 40.0,    # Regulated Biomedical / Industrial HazMat containment bay (Keesara Wing B)
}

MALKAJGIRI_EDGES = [
    ("MED", "DND", "NH-44 North Medchal-Dundigal Expressway", "National Highway", 12.0, 70, 2400, 0.26),
    ("MED", "ALW", "NH-44 Central Medchal-Alwal Corridor", "National Highway", 11.5, 65, 2200, 0.34),
    ("DND", "QTB", "Dundigal-Qutballapur Industrial Link", "Industrial Arterial", 10.5, 60, 1900, 0.36),
    ("QTB", "ALW", "Qutballapur-Alwal Cross Arterial", "Industrial Arterial", 9.5, 50, 1650, 0.44),
    ("QTB", "BAL", "Jeedimetla-Balanagar IDA Spine", "Industrial Arterial", 10.0, 55, 1800, 0.54),
    ("ALW", "BAL", "Alwal-Balanagar Rail-Overbridge Road", "Urban Arterial", 8.5, 45, 1450, 0.58),
    ("BCH", "DND", "Bachupally-Dundigal ORR Link", "Outer Ring Arterial", 12.0, 70, 2300, 0.24),
    ("BCH", "KKP", "Bachupally-Kukatpally IT Expressway", "Urban Arterial", 10.0, 55, 1850, 0.48),
    ("KKP", "QTB", "Kukatpally-Qutballapur Tech-Industry Link", "Urban Arterial", 9.0, 50, 1600, 0.52),
    ("KKP", "BAL", "NH-65 Kukatpally-Balanagar Highway", "National Highway", 11.0, 60, 2100, 0.62),
    ("BAL", "MKG", "Balanagar-Malkajgiri Rail Corridor Road", "Market Collector", 7.4, 40, 1250, 0.66),
    ("ALW", "MKG", "Alwal-Malkajgiri Cantonment Road", "Market Collector", 7.2, 40, 1200, 0.60),
    ("ALW", "KPR", "Alwal-Kapra Tech Link", "Urban Arterial", 8.8, 48, 1500, 0.42),
    ("MKG", "KPR", "Malkajgiri-Kapra ECIL Road", "Market Collector", 7.6, 42, 1300, 0.56),
    ("MKG", "UPL", "Malkajgiri-Uppal Medical Corridor", "Urban Arterial", 8.6, 45, 1500, 0.62),
    ("UPL", "MDP", "Uppal-Medipally Hospital Highway", "National Highway", 11.0, 60, 2100, 0.54),
    ("KPR", "MDP", "Kapra-Medipally Bypass", "Urban Arterial", 8.8, 50, 1550, 0.44),
    ("MDP", "GHK", "NH-163 Medipally-Ghatkesar WtE Highway", "National Highway", 11.5, 65, 2200, 0.34),
    ("MED", "SHM", "Medchal-Shamirpet Biotech Orbital", "Outer Ring Arterial", 11.5, 65, 2100, 0.22),
    ("SHM", "KPR", "Shamirpet-Kapra R&D Link", "Urban Arterial", 9.2, 52, 1600, 0.32),
    ("SHM", "KSR", "Shamirpet-Keesara MRF Bypass", "Outer Ring Arterial", 11.0, 65, 2000, 0.24),
    ("KPR", "KSR", "Kapra-Keesara Recovery Corridor", "Urban Arterial", 9.5, 55, 1650, 0.35),
    ("KSR", "GHK", "Keesara-Ghatkesar Circular Hub Link", "Outer Ring Arterial", 11.0, 65, 2050, 0.26),
]

FLEET_PROFILES = {
    "Bio-Waste-to-Energy Compactor (Heavy)": {
        "min_width_m": 8.0, "w_time": 1.4, "w_hazard": 2.4, "w_plume": 10.0,
        "speed_mult": 0.90, "signal_mult": 1.10, "target_hub": "GHK",
    },
    "E-Waste & Tech Recycling Van": {
        "min_width_m": 6.0, "w_time": 1.5, "w_hazard": 2.1, "w_plume": 10.0,
        "speed_mult": 1.0, "signal_mult": 0.95, "target_hub": "KSR",
    },
    "Bio-Hazard & Odor Response Unit": {
        "min_width_m": 5.5, "w_time": 2.6, "w_hazard": 3.2, "w_plume": 6.0,
        "speed_mult": 1.15, "signal_mult": 0.50, "target_hub": "KSR",
    },
    "Industrial Toxic & HazMat Containment Rig": {
        "min_width_m": 8.5, "w_time": 2.8, "w_hazard": 3.5, "w_plume": 1.5,
        "speed_mult": 1.10, "signal_mult": 0.35, "target_hub": "KSR",
    },
}

def compute_corridor_speed(speed_lim: float, traffic: float, speed_mult: float) -> float:
    v_free = speed_lim * speed_mult
    v_eff = v_free * (1.0 - 0.58 * (traffic ** 1.3))
    return max(10.0, min(v_free, v_eff))

def get_assumptions_register() -> pd.DataFrame:
    rows = [
        ("Spatial Grid Span", 1008.0, "sq km", "Medchal-Malkajgiri District Profile (36 km x 28 km schematic)", 2026, "Schematic Network Approximation"),
        ("Heavy Compactor Fuel Economy", 3.5, "km/litre", "CPHEEO / Municipal Refuse Compactor Diesel Benchmark", 2024, "Sourced Engineering Benchmark"),
        ("Diesel Emission Factor", 2.68, "kg CO2/litre", "IPCC / India GHG Platform Transport Emission Factor", 2024, "Sourced Engineering Benchmark"),
        ("Ghatkesar Bio-WtE Capacity", 60.0, "tonnes/day", "Hypothetical Decentralised Anaerobic Digestion Hub (Wet Organic Stream)", 2026, "Modelled Infrastructure Assumption"),
        ("Keesara E-Waste MRF Wing Capacity", 35.0, "tonnes/day", "Hypothetical Segregated E-Waste & Tech MRF Bay (E-Waste Rules 2022)", 2026, "Modelled Infrastructure Assumption"),
        ("Keesara HazMat/Bio-Hazard Bay Capacity", 40.0, "tonnes/day", "Hypothetical Segregated Containment Bay (BMW / Hazardous Rules)", 2026, "Modelled Infrastructure Assumption"),
        ("Clean Organic Bio-WtE Yield", 480.0, "kWh/tonne", "MNRE / CPHEEO Biogas-to-Electricity Conversion Range", 2024, "Sourced Technical Benchmark"),
        ("Organic Landfill CO2e Avoidance", 420.0, "kg CO2e/tonne", "CDM / IPCC Methane Avoidance Factor for Anaerobic Digestion", 2023, "Sourced Lifecycle Factor"),
        ("Dry Recyclable CO2e Avoidance", 650.0, "kg CO2e/tonne", "CSTEP / Circular Material Substitution Factor", 2023, "Sourced Lifecycle Factor"),
        ("Contaminated Reject Disposal Cost", 950.0, "INR/tonne", "Modelled Tipping & Secondary Sorting Penalty", 2026, "Modelling Assumption"),
        ("Fleet Daily Tonnage Capacity", 135.0, "tonnes/day", "Fixed Fleet Constraint Held Constant Across Strategies", 2026, "Controlled Experiment Constant"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Unit", "Reference_or_Basis", "Year", "Classification"])
