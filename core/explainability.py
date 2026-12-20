"""Shared chemical-category labels for current PCA explanation outputs."""

_FEATURE_CATEGORY_KW = [
    ("charge_distribution", ["charge", "ADCH", "Gasteiger"]),
    ("reactivity_fukui", ["f_plus", "f_minus", "f_zero", "Dualf", "Fukui"]),
    ("electrostatic", ["ESP", "Vs_", "Vbar", "sigma2", "nu", "Pi", "S_plus", "S_minus"]),
    ("ALIE", ["ALIE", "Is_", "Ibar"]),
    ("energy_levels", ["HOMO", "LUMO", "Gap", "Fermi", "Electrophilicity"]),
    ("dipole", ["Dipole", "dipole"]),
    ("hydrophobicity", ["SLogP", "Crippen", "logP"]),
    ("polarity_surface", ["TPSA", "HBA", "HBD", "NumHAcceptors", "NumHDonors"]),
    ("topology_shape", [
        "Zagreb", "ZMIC", "RPCG", "BalabanJ", "BCUT", "EState",
        "Diameter", "Radius", "Asphericity", "Eccentricity", "Inertial",
        "PMI", "NPR", "Spherocity",
    ]),
    ("bonding_conformation", [
        "WBO", "rotatable", "NumRotatable", "Ring", "nHetero",
        "NumHeteroatoms", "NumSpiro", "NumBridgehead", "NumAmide",
    ]),
    ("molecular_size", [
        "MW", "MolWt", "MolMR", "Heavy", "NumValence", "Labute",
        "MolVolume", "volume", "head_volume", "tail_volume",
    ]),
    ("electronic_indices", ["MaxAbsEState", "MinAbsEState", "MaxEState", "MinEState"]),
    ("fraction_sp3", ["Fsp3", "FractionCSP3"]),
    ("aromaticity", ["Aromatic", "nArom"]),
    ("QED", ["QED"]),
]


def categorize_feature(feature_name: str) -> str:
    """Map a descriptor name to its reporting category."""
    normalized = feature_name.lower()
    for category, keywords in _FEATURE_CATEGORY_KW:
        if any(keyword.lower() in normalized for keyword in keywords):
            return category
    return "other"
