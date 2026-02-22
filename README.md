# Protein Structure Predictor

Inspired by **AlphaFold 3** (Abramson et al., *Nature*, 2024) — a web-based protein structure prediction tool powered by ESMFold and the Chou-Fasman algorithm.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Flask](https://img.shields.io/badge/Flask-Web_App-green)
![3Dmol.js](https://img.shields.io/badge/3Dmol.js-3D_Viewer-orange)

## Features

- **3D Structure Prediction** via ESMFold API (Meta AI)
- **Secondary Structure Prediction** using Chou-Fasman algorithm
- **Interactive 3D Viewer** with 3Dmol.js (rotate, zoom, pan)
- **Multiple visualization styles**: Cartoon, Stick, Sphere, Line
- **Color schemes**: pLDDT confidence, Secondary Structure, Chain, Spectrum
- **Sequence Analysis**: molecular weight, hydrophobicity (GRAVY), charge, amino acid composition
- **Charts**: pLDDT per-residue confidence, hydrophobicity profile, AA composition
- **PDB file download**
- **5 built-in example proteins**: Insulin, Ubiquitin, GFP, Villin Headpiece, Trp-cage
- Also includes a **CLI version** with matplotlib visualizations

## Quick Start

### Web Application

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000** in your browser.

### CLI Version

```bash
python protein_predictor.py
```

## Screenshots

### Web App
- Left panel: sequence input, example proteins, analysis results
- Right panel: interactive 3D viewer, pLDDT chart, hydrophobicity profile

### How to Use
1. Select an example protein or paste your own amino acid sequence
2. Click **"Predict Structure"**
3. Interact with the 3D model (drag to rotate, scroll to zoom)
4. Switch view styles and color schemes
5. Download the PDB file for use in PyMOL, ChimeraX, or Mol*

## Architecture

```
protein_structure_predictor/
├── app.py                  # Flask backend
├── protein_predictor.py    # CLI version
├── templates/
│   └── index.html          # Frontend (3Dmol.js + Chart.js)
├── requirements.txt
└── README.md
```

### Backend (Flask)
- `/` — Serves the web UI
- `/api/predict` (POST) — Accepts amino acid sequence, returns predicted structure + analysis
- `/api/examples` (GET) — Returns built-in example sequences

### Frontend
- **3Dmol.js** — Interactive 3D protein structure viewer
- **Chart.js** — pLDDT confidence and hydrophobicity charts

### Prediction Pipeline
1. **Sequence validation** — Checks for valid amino acid codes (max 400 residues)
2. **Sequence analysis** — MW, GRAVY, net charge, AA composition
3. **Secondary structure** — Chou-Fasman algorithm (helix/sheet/coil)
4. **3D structure** — ESMFold API call for atomic coordinates
5. **Visualization** — Interactive 3D model + analysis charts

## References

- Abramson, J. et al. "Accurate structure prediction of biomolecular interactions with AlphaFold 3." *Nature* 630, 493–500 (2024).
- Lin, Z. et al. "Evolutionary-scale prediction of atomic-level protein structure with a language model." *Science* 379, 1123–1130 (2023). (ESMFold)
- Chou, P.Y. & Fasman, G.D. "Prediction of protein conformation." *Biochemistry* 13, 222–245 (1974).

## License

MIT License
