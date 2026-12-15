"""Attack-family -> MITRE ATT&CK mapping with documented rationale (R2).

Mapping is family-level, not tactic ground truth: CIC-IDS2018 labels name the
attack tool/family, so each mapping states why the technique fits and where
it is approximate. The classifier supplies confidence; below the abstention
threshold the API returns Unassigned with the reason.
"""

FAMILIES = ["benign", "brute_force", "dos", "ddos", "web", "infiltration", "botnet"]

# raw CIC label (lowercased) -> family
LABEL_TO_FAMILY = {
    "benign": "benign",
    "ftp-bruteforce": "brute_force",
    "ssh-bruteforce": "brute_force",
    "brute force -web": "web",
    "brute force -xss": "web",
    "sql injection": "web",
    "dos attacks-goldeneye": "dos",
    "dos attacks-hulk": "dos",
    "dos attacks-slowhttptest": "dos",
    "dos attacks-slowloris": "dos",
    "ddos attacks-loic-http": "ddos",
    "ddos attacks-loic-udp": "ddos",
    "ddos attack-hoic": "ddos",
    "infilteration": "infiltration",
    "infiltration": "infiltration",
    "bot": "botnet",
}

MITRE_MAP = {
    "brute_force": {
        "tactic": "Credential Access",
        "technique_id": "T1110",
        "technique": "Brute Force",
        "rationale": "FTP/SSH password-guessing tools in the dataset map directly to T1110.",
    },
    "dos": {
        "tactic": "Impact",
        "technique_id": "T1499",
        "technique": "Endpoint Denial of Service",
        "rationale": "Single-source application-layer DoS tools (Hulk, GoldenEye, Slowloris, SlowHTTPTest) target service availability from one origin: T1499 rather than distributed T1498.",
    },
    "ddos": {
        "tactic": "Impact",
        "technique_id": "T1498",
        "technique": "Network Denial of Service",
        "rationale": "LOIC/HOIC volumetric floods are the canonical T1498 pattern.",
    },
    "web": {
        "tactic": "Initial Access",
        "technique_id": "T1190",
        "technique": "Exploit Public-Facing Application",
        "rationale": "Web brute force, XSS and SQL injection against a public web app map to T1190; credential guessing against the web login would also fit T1110, noted as ambiguity.",
    },
    "infiltration": {
        "tactic": "Initial Access / Lateral Movement",
        "technique_id": "T1078/T1021",
        "technique": "Valid Accounts / Remote Services",
        "rationale": "Dataset infiltration is an insider-style compromise spreading via remote services; exact entry vector is not in flow labels, so this mapping is approximate and confidence-gated hardest.",
    },
    "botnet": {
        "tactic": "Command and Control",
        "technique_id": "T1071",
        "technique": "Application Layer Protocol",
        "rationale": "Bot flows are C2 beaconing over application protocols (T1071); payload staging would be T1105 but is not observable in aggregate flows.",
    },
}


def family_for_label(label: str) -> str | None:
    return LABEL_TO_FAMILY.get(str(label).strip().lower())
