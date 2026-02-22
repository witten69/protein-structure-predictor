"""
Protein Structure Predictor - Web Application
Flask backend + 3Dmol.js frontend
"""

from flask import Flask, render_template, request, jsonify
import math
import urllib.request
import urllib.error
from collections import defaultdict

app = Flask(__name__)

# ============================================================
# Chou-Fasman Parameters & Functions (from protein_predictor.py)
# ============================================================

CHOU_FASMAN_PARAMS = {
    'A': {'Pa': 142, 'Pb': 83,  'Pt': 66},
    'R': {'Pa': 98,  'Pb': 93,  'Pt': 95},
    'N': {'Pa': 67,  'Pb': 89,  'Pt': 156},
    'D': {'Pa': 101, 'Pb': 54,  'Pt': 146},
    'C': {'Pa': 70,  'Pb': 119, 'Pt': 119},
    'E': {'Pa': 151, 'Pb': 37,  'Pt': 74},
    'Q': {'Pa': 111, 'Pb': 110, 'Pt': 98},
    'G': {'Pa': 57,  'Pb': 75,  'Pt': 156},
    'H': {'Pa': 100, 'Pb': 87,  'Pt': 95},
    'I': {'Pa': 108, 'Pb': 160, 'Pt': 47},
    'L': {'Pa': 121, 'Pb': 130, 'Pt': 59},
    'K': {'Pa': 114, 'Pb': 74,  'Pt': 101},
    'M': {'Pa': 145, 'Pb': 105, 'Pt': 60},
    'F': {'Pa': 113, 'Pb': 138, 'Pt': 60},
    'P': {'Pa': 57,  'Pb': 55,  'Pt': 152},
    'S': {'Pa': 77,  'Pb': 75,  'Pt': 143},
    'T': {'Pa': 83,  'Pb': 119, 'Pt': 96},
    'W': {'Pa': 108, 'Pb': 137, 'Pt': 96},
    'Y': {'Pa': 69,  'Pb': 147, 'Pt': 114},
    'V': {'Pa': 106, 'Pb': 170, 'Pt': 50},
}

AA_PROPERTIES = {
    'A': {'hydrophobicity': 1.8, 'charge': 0, 'mw': 89.1, 'type': 'nonpolar'},
    'R': {'hydrophobicity': -4.5, 'charge': 1, 'mw': 174.2, 'type': 'positive'},
    'N': {'hydrophobicity': -3.5, 'charge': 0, 'mw': 132.1, 'type': 'polar'},
    'D': {'hydrophobicity': -3.5, 'charge': -1, 'mw': 133.1, 'type': 'negative'},
    'C': {'hydrophobicity': 2.5, 'charge': 0, 'mw': 121.2, 'type': 'polar'},
    'E': {'hydrophobicity': -3.5, 'charge': -1, 'mw': 147.1, 'type': 'negative'},
    'Q': {'hydrophobicity': -3.5, 'charge': 0, 'mw': 146.2, 'type': 'polar'},
    'G': {'hydrophobicity': -0.4, 'charge': 0, 'mw': 75.0, 'type': 'nonpolar'},
    'H': {'hydrophobicity': -3.2, 'charge': 0, 'mw': 155.2, 'type': 'positive'},
    'I': {'hydrophobicity': 4.5, 'charge': 0, 'mw': 131.2, 'type': 'nonpolar'},
    'L': {'hydrophobicity': 3.8, 'charge': 0, 'mw': 131.2, 'type': 'nonpolar'},
    'K': {'hydrophobicity': -3.9, 'charge': 1, 'mw': 146.2, 'type': 'positive'},
    'M': {'hydrophobicity': 1.9, 'charge': 0, 'mw': 149.2, 'type': 'nonpolar'},
    'F': {'hydrophobicity': 2.8, 'charge': 0, 'mw': 165.2, 'type': 'nonpolar'},
    'P': {'hydrophobicity': -1.6, 'charge': 0, 'mw': 115.1, 'type': 'nonpolar'},
    'S': {'hydrophobicity': -0.8, 'charge': 0, 'mw': 105.1, 'type': 'polar'},
    'T': {'hydrophobicity': -0.7, 'charge': 0, 'mw': 119.1, 'type': 'polar'},
    'W': {'hydrophobicity': -0.9, 'charge': 0, 'mw': 204.2, 'type': 'nonpolar'},
    'Y': {'hydrophobicity': -1.3, 'charge': 0, 'mw': 181.2, 'type': 'polar'},
    'V': {'hydrophobicity': 4.2, 'charge': 0, 'mw': 117.1, 'type': 'nonpolar'},
}

EXAMPLE_SEQUENCES = {
    'insulin': {
        'name': 'Insulin B Chain (Human)',
        'sequence': 'FVNQHLCGSHLVEALYLVCGERGFFYTPKT',
        'description': '30 aa, blood sugar regulation hormone'
    },
    'ubiquitin': {
        'name': 'Ubiquitin',
        'sequence': 'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG',
        'description': '76 aa, protein degradation signal'
    },
    'gfp': {
        'name': 'GFP Fragment',
        'sequence': 'MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQ',
        'description': '79 aa, green fluorescent protein'
    },
    'villin': {
        'name': 'Villin Headpiece',
        'sequence': 'MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF',
        'description': '36 aa, protein folding model'
    },
    'trpcage': {
        'name': 'Trp-cage Miniprotein',
        'sequence': 'NLYIQWLKDGGPSSGRPPPS',
        'description': '20 aa, smallest folding protein'
    },
}


def predict_secondary_structure(sequence):
    n = len(sequence)
    if n == 0:
        return ""
    helix_score = []
    sheet_score = []
    turn_score = []
    for aa in sequence.upper():
        params = CHOU_FASMAN_PARAMS.get(aa, {'Pa': 100, 'Pb': 100, 'Pt': 100})
        helix_score.append(params['Pa'])
        sheet_score.append(params['Pb'])
        turn_score.append(params['Pt'])
    ss = ['C'] * n
    for i in range(n - 3):
        avg_pa = sum(helix_score[i:i+4]) / 4
        if avg_pa > 103:
            start = max(0, i - 1)
            end = min(n, i + 5)
            for j in range(start, end):
                if ss[j] != 'H':
                    local_pa = sum(helix_score[max(0,j-1):min(n,j+2)]) / min(3, min(n,j+2) - max(0,j-1))
                    if local_pa > 100:
                        ss[j] = 'H'
    for i in range(n - 2):
        avg_pb = sum(sheet_score[i:i+3]) / 3
        if avg_pb > 105:
            start = max(0, i - 1)
            end = min(n, i + 4)
            for j in range(start, end):
                if ss[j] == 'C':
                    local_pb = sum(sheet_score[max(0,j-1):min(n,j+2)]) / min(3, min(n,j+2) - max(0,j-1))
                    if local_pb > 100:
                        ss[j] = 'E'
    return ''.join(ss)


def analyze_sequence(sequence):
    n = len(sequence)
    if n == 0:
        return {}
    composition = defaultdict(int)
    for aa in sequence:
        composition[aa] += 1
    mw = sum(AA_PROPERTIES.get(aa, {}).get('mw', 110) for aa in sequence)
    mw -= (n - 1) * 18.02
    gravy = sum(AA_PROPERTIES.get(aa, {}).get('hydrophobicity', 0) for aa in sequence) / n
    net_charge = sum(AA_PROPERTIES.get(aa, {}).get('charge', 0) for aa in sequence)
    pos_residues = sum(1 for aa in sequence if aa in 'RKH')
    neg_residues = sum(1 for aa in sequence if aa in 'DE')
    type_counts = defaultdict(int)
    for aa in sequence:
        aa_type = AA_PROPERTIES.get(aa, {}).get('type', 'unknown')
        type_counts[aa_type] += 1
    # Hydrophobicity profile
    hydro_values = [AA_PROPERTIES.get(aa, {}).get('hydrophobicity', 0) for aa in sequence]
    window = 9
    smoothed = []
    for i in range(len(hydro_values)):
        start = max(0, i - window // 2)
        end = min(len(hydro_values), i + window // 2 + 1)
        smoothed.append(round(sum(hydro_values[start:end]) / (end - start), 3))
    return {
        'length': n,
        'molecular_weight': round(mw, 1),
        'gravy': round(gravy, 3),
        'net_charge': net_charge,
        'positive_residues': pos_residues,
        'negative_residues': neg_residues,
        'composition': dict(sorted(composition.items(), key=lambda x: -x[1])),
        'type_distribution': dict(type_counts),
        'hydrophobicity_profile': smoothed,
    }


def validate_sequence(sequence):
    valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
    sequence = sequence.upper().strip()
    if sequence.startswith('>'):
        lines = sequence.split('\n')
        sequence = ''.join(line.strip() for line in lines[1:] if not line.startswith('>'))
    sequence = ''.join(c for c in sequence if c.isalpha())
    invalid_chars = set(sequence) - valid_aa
    if invalid_chars:
        return None, f"Invalid amino acid codes: {', '.join(sorted(invalid_chars))}"
    if len(sequence) < 5:
        return None, "Sequence too short (minimum 5 amino acids)"
    if len(sequence) > 400:
        sequence = sequence[:400]
    return sequence, None


def predict_3d_esmfold(sequence):
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    data = sequence.encode('utf-8')
    req = urllib.request.Request(url, data=data, method='POST')
    req.add_header('Content-Type', 'text/plain')
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return response.read().decode('utf-8'), None
    except Exception as e:
        return None, str(e)


def parse_pdb_for_analysis(pdb_string):
    """Parse PDB and extract per-residue data for frontend charts."""
    ca_atoms = []
    for line in pdb_string.split('\n'):
        if (line.startswith('ATOM') or line.startswith('HETATM')):
            try:
                name = line[12:16].strip()
                if name == 'CA':
                    ca_atoms.append({
                        'resSeq': int(line[22:26].strip()),
                        'resName': line[17:20].strip(),
                        'x': float(line[30:38].strip()),
                        'y': float(line[38:46].strip()),
                        'z': float(line[46:54].strip()),
                        'bfactor': float(line[60:66].strip()) if len(line) > 66 else 50.0,
                    })
            except (ValueError, IndexError):
                continue

    bfactors = [a['bfactor'] for a in ca_atoms]
    n = len(ca_atoms)

    # Distance map (subsample if large)
    step = max(1, n // 100)
    sampled = ca_atoms[::step]
    ns = len(sampled)
    distance_map = []
    for i in range(ns):
        row = []
        for j in range(ns):
            dx = sampled[i]['x'] - sampled[j]['x']
            dy = sampled[i]['y'] - sampled[j]['y']
            dz = sampled[i]['z'] - sampled[j]['z']
            row.append(round(math.sqrt(dx*dx + dy*dy + dz*dz), 1))
        distance_map.append(row)

    # Ca-Ca distance stats
    ca_distances = []
    for i in range(n - 1):
        dx = ca_atoms[i]['x'] - ca_atoms[i+1]['x']
        dy = ca_atoms[i]['y'] - ca_atoms[i+1]['y']
        dz = ca_atoms[i]['z'] - ca_atoms[i+1]['z']
        ca_distances.append(round(math.sqrt(dx*dx + dy*dy + dz*dz), 2))

    avg_ca_dist = round(sum(ca_distances) / len(ca_distances), 2) if ca_distances else 0

    return {
        'bfactors': bfactors,
        'distance_map': distance_map,
        'num_atoms_total': pdb_string.count('\nATOM'),
        'num_ca': n,
        'avg_ca_distance': avg_ca_dist,
    }


# ============================================================
# Routes
# ============================================================

@app.route('/')
def index():
    return render_template('index.html', examples=EXAMPLE_SEQUENCES)


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    sequence = data.get('sequence', '')

    sequence, error = validate_sequence(sequence)
    if error:
        return jsonify({'error': error}), 400

    # 1. Sequence analysis
    analysis = analyze_sequence(sequence)

    # 2. Secondary structure
    ss = predict_secondary_structure(sequence)
    helix_count = ss.count('H')
    sheet_count = ss.count('E')
    coil_count = ss.count('C')
    total = len(ss)

    ss_data = {
        'sequence': ss,
        'helix_pct': round(helix_count / total * 100, 1),
        'sheet_pct': round(sheet_count / total * 100, 1),
        'coil_pct': round(coil_count / total * 100, 1),
    }

    # 3. 3D structure prediction via ESMFold
    pdb_string, api_error = predict_3d_esmfold(sequence)

    pdb_analysis = None
    if pdb_string:
        pdb_analysis = parse_pdb_for_analysis(pdb_string)

    return jsonify({
        'sequence': sequence,
        'analysis': analysis,
        'secondary_structure': ss_data,
        'pdb': pdb_string,
        'pdb_analysis': pdb_analysis,
        'api_error': api_error,
    })


@app.route('/api/examples')
def examples():
    return jsonify(EXAMPLE_SEQUENCES)


if __name__ == '__main__':
    print("=" * 60)
    print("  Protein Structure Predictor - Web Server")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
