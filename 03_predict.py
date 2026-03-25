"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        PLANTAR PRESSURE PIPELINE — STEP 3 (Inference)                      ║
║        Load trained model → Classify new sensor readings                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
 
Usage:
 
  # Predict on a CSV that has the same 18 columns as the training set
  python 03_predict.py --csv new_readings.csv
 
  # Predict a single reading via command-line JSON
  python 03_predict.py --json '{"acc_x":0.5,"acc_y":0.1,"acc_z":9.8,
      "gyro_x":-0.3,"gyro_y":-0.7,"gyro_z":0.2,
      "orientation_qx":-0.66,"orientation_qy":-0.49,
      "orientation_qz":0.34,"orientation_qw":-0.82,
      "emg_muscle1":0.05,"emg_muscle2":0.08,
      "emg_muscle3":0.06,"emg_muscle4":0.07,
      "heel_pressure":190.6,"midfoot_pressure":148.3,
      "forefoot_pressure":91.3,"tibia_bone_force":1681.7}'
 
  # Run demo on random synthetic sample
  python 03_predict.py --demo
 
Requirements: numpy, pandas, scikit-learn
"""
 
import argparse
import json
import pickle
import struct
import numpy as np
import pandas as pd
 
# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH  = 'BM_Results/model.pkl'
OUTPUT_DIR  = 'BM_Results'
 
# STL generation params (must match 01_foot_pipeline.py)
BASE_THICKNESS = 5.0
MAX_ARCH_HEIGHT = 8.0
MAX_HEEL_HEIGHT = 6.0
MAX_FORE_HEIGHT = 5.0
NORMAL_EXTRA    = 1.5
INSOLE_GRID     = 40
CELL_SIZE_MM    = 3.0
 
 
# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def load_model(path=MODEL_PATH):
    """Load pickled model bundle: {model, scaler, le, features}."""
    with open(path, 'rb') as f:
        return pickle.load(f)
 
 
def engineer_features(df_raw):
    """
    Add derived pressure features to raw sensor DataFrame.
    Must be called before predict().
    """
    df = df_raw.copy()
    df['total_pressure'] = df['heel_pressure'] + df['midfoot_pressure'] + df['forefoot_pressure']
    df['heel_ratio']     = df['heel_pressure']    / df['total_pressure']
    df['mid_ratio']      = df['midfoot_pressure'] / df['total_pressure']
    df['fore_ratio']     = df['forefoot_pressure']/ df['total_pressure']
    df['arch_index']     = df['midfoot_pressure'] / (df['heel_pressure'] + df['forefoot_pressure'])
    return df
 
 
def compute_cop(row):
    """
    Compute normalised Center of Pressure (0–1 scale).
 
    Returns: (cop_x: float, cop_y: float)
      cop_y  0=heel, 1=forefoot
      cop_x  0=lateral, 1=medial
    """
    total = row['total_pressure']
    cop_y = (
        row['heel_pressure']    * 0.0 +
        row['midfoot_pressure'] * 0.5 +
        row['forefoot_pressure']* 1.0
    ) / total
    cop_x = float(np.clip(0.5 + (row['mid_ratio'] - 0.22) * 2.0, 0.05, 0.95))
    return cop_x, cop_y
 
 
def predict(bundle, df_engineered):
    """
    Run inference.
 
    Args:
        bundle          : dict loaded from model.pkl
        df_engineered   : DataFrame with engineered features (from engineer_features())
 
    Returns:
        predictions : list of str foot-type labels
        probabilities : 2D numpy array (n_samples × n_classes)
    """
    X_raw   = df_engineered[bundle['features']].values
    X_scaled = bundle['scaler'].transform(X_raw)
    y_enc   = bundle['model'].predict(X_scaled)
    y_prob  = bundle['model'].predict_proba(X_scaled)
    labels  = bundle['le'].inverse_transform(y_enc)
    return labels.tolist(), y_prob
 
 
def orthotic_recommendation(foot_type):
    """Return text prescription for a given foot type."""
    recs = {
        'Flat Foot':  {
            'insole':    'Arch Support Insole',
            'details':   [
                'Raise medial arch (up to 8mm at peak)',
                'Correct overpronation gait pattern',
                'Redistribute midfoot pressure outward',
                'Recommended material: EVA foam + carbon fibre shank',
            ],
            'cop_note':  'CoP currently shifted medially — orthotic pushes it lateral/central',
        },
        'Cavus Foot': {
            'insole':    'Shock Absorption Insole',
            'details':   [
                'Heel cushion pad (up to 6mm)',
                'Forefoot metatarsal pad (up to 5mm)',
                'Lateral wedge to prevent supination',
                'Recommended material: TPU + silicone gel heel cup',
            ],
            'cop_note':  'CoP currently shifted laterally — orthotic provides medial support',
        },
        'Normal':     {
            'insole':    'Minimal Support Insole',
            'details':   [
                'Thin uniform cushioning layer (+1.5mm)',
                'Preserve natural arch and gait mechanics',
                'Light shock absorption for daily comfort',
                'Recommended material: thin memory foam',
            ],
            'cop_note':  'CoP is well-balanced — minimal correction needed',
        },
    }
    return recs.get(foot_type, {})
 
 
def pressure_to_heightmap(heel_p, mid_p, fore_p, foot_type, grid_size=INSOLE_GRID):
    """Convert pressure readings to 2D insole height map (mm)."""
    hm = np.zeros((grid_size, grid_size), dtype=np.float32)
    cx = grid_size // 2
    for i in range(grid_size):
        for j in range(grid_size):
            ny = i / grid_size
            w  = 0.3 + 0.3 * ny
            if abs(j - cx) < cx * w:
                hm[i, j] = BASE_THICKNESS
    for i in range(grid_size):
        for j in range(grid_size):
            if hm[i, j] == 0:
                continue
            ny = i / grid_size
            nx = j / grid_size
            if foot_type == 'Flat Foot':
                if 0.35 < ny < 0.65 and 0.4 < nx < 0.65:
                    d = np.sqrt((ny - 0.5)**2 + (nx - 0.5)**2)
                    hm[i, j] += max(0.0, MAX_ARCH_HEIGHT * (1.0 - d / 0.2))
            elif foot_type == 'Cavus Foot':
                dh = np.sqrt((ny - 0.10)**2 + (nx - 0.5)**2)
                df_ = np.sqrt((ny - 0.85)**2 + (nx - 0.5)**2)
                hm[i, j] += max(0.0, MAX_HEEL_HEIGHT * (1.0 - dh / 0.2))
                hm[i, j] += max(0.0, MAX_FORE_HEIGHT * (1.0 - df_ / 0.25))
            else:
                hm[i, j] += NORMAL_EXTRA
    return hm
 
 
def heightmap_to_stl(hm, filename, scale_xy=CELL_SIZE_MM):
    """Write binary STL from 2D height map array."""
    triangles = []
 
    def tri_normal(p0, p1, p2):
        v1 = np.array(p1) - np.array(p0)
        v2 = np.array(p2) - np.array(p0)
        n  = np.cross(v1, v2)
        ln = np.linalg.norm(n)
        return (n / ln if ln > 1e-9 else n).tolist()
 
    rows, cols = hm.shape
    for i in range(rows - 1):
        for j in range(cols - 1):
            if hm[i,j]==0 and hm[i+1,j]==0 and hm[i,j+1]==0 and hm[i+1,j+1]==0:
                continue
            p00 = [j*scale_xy,     i*scale_xy,     float(hm[i,   j  ])]
            p10 = [(j+1)*scale_xy, i*scale_xy,     float(hm[i,   j+1])]
            p01 = [j*scale_xy,     (i+1)*scale_xy, float(hm[i+1, j  ])]
            p11 = [(j+1)*scale_xy, (i+1)*scale_xy, float(hm[i+1, j+1])]
            triangles.append((p00, p10, p11))
            triangles.append((p00, p11, p01))
 
    with open(filename, 'wb') as f:
        header = b'Orthotic Insole - Foot Analysis Pipeline' + b'\x00' * 40
        f.write(header[:80])
        f.write(struct.pack('<I', len(triangles)))
        for p0, p1, p2 in triangles:
            n = tri_normal(p0, p1, p2)
            f.write(struct.pack('<fff', *n))
            for p in [p0, p1, p2]:
                f.write(struct.pack('<fff', *p))
            f.write(struct.pack('<H', 0))
    return len(triangles)
 
 
def run_full_prediction(bundle, df_raw, save_stl=True):
    """
    Full end-to-end prediction + orthotic generation for a DataFrame.
 
    Args:
        bundle   : loaded model bundle
        df_raw   : DataFrame with raw sensor columns
        save_stl : whether to write .stl files
 
    Returns:
        results : list of dicts with keys:
                  foot_type, probabilities, cop_x, cop_y, recommendation, stl_file
    """
    df = engineer_features(df_raw)
    labels, probs = predict(bundle, df)
    class_names   = bundle['le'].classes_
 
    results = []
    for idx, row in df.iterrows():
        ft   = labels[idx if idx < len(labels) else 0]
        prob = probs[idx if idx < len(probs) else 0]
        cx, cy = compute_cop(row)
        rec    = orthotic_recommendation(ft)
 
        stl_file = None
        if save_stl:
            hm       = pressure_to_heightmap(row['heel_pressure'],
                                             row['midfoot_pressure'],
                                             row['forefoot_pressure'], ft)
            stl_file = f"{OUTPUT_DIR}/insole_sample{idx}_{ft.replace(' ','_')}.stl"
            heightmap_to_stl(hm, stl_file)
 
        results.append({
            'sample_idx':    idx,
            'foot_type':     ft,
            'probabilities': {c: float(f'{p:.4f}') for c, p in zip(class_names, prob)},
            'cop_x':         float(f'{cx:.4f}'),
            'cop_y':         float(f'{cy:.4f}'),
            'recommendation': rec,
            'stl_file':      stl_file,
        })
 
    return results
 
 
def print_result(r):
    """Pretty-print a single prediction result."""
    ft  = r['foot_type']
    rec = r['recommendation']
    icons = {'Flat Foot': '🦶', 'Cavus Foot': '⚡', 'Normal': '✅'}
    icon  = icons.get(ft, '?')
 
    print(f"\n  {'─'*56}")
    print(f"  Sample #{r['sample_idx']}")
    print(f"  {'─'*56}")
    print(f"  {icon}  Foot Type     : {ft}")
    print(f"  📊 Probabilities  :")
    for cls, p in r['probabilities'].items():
        bar = '█' * int(float(p) * 30)
        print(f"       {cls:12s}  {float(p)*100:5.1f}%  {bar}")
    print(f"  📍 CoP Position   : x={r['cop_x']:.3f}, y={r['cop_y']:.3f}  (0=lateral/heel, 1=medial/toe)")
    print(f"  📋 CoP Note       : {rec.get('cop_note','')}")
    print(f"\n  🖨️  Prescription  : {rec.get('insole','')}")
    for d in rec.get('details', []):
        print(f"       • {d}")
    if r['stl_file']:
        print(f"\n  💾 STL saved      : {r['stl_file']}")
    print(f"  {'─'*56}")
 
 
# ──────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Predict foot type from plantar pressure sensor data.'
    )
    parser.add_argument('--csv',   help='Path to CSV file with sensor readings')
    parser.add_argument('--json',  help='JSON string of a single reading')
    parser.add_argument('--demo',  action='store_true',
                        help='Run on a synthetic demo sample')
    parser.add_argument('--no-stl', action='store_true',
                        help='Skip STL file generation')
    args = parser.parse_args()
 
    print("\n" + "=" * 60)
    print(" PLANTAR PRESSURE — FOOT TYPE PREDICTION")
    print("=" * 60)
 
    # Load model
    print(f"\n  Loading model from: {MODEL_PATH}")
    bundle = load_model(MODEL_PATH)
    print(f"  Classes: {bundle['le'].classes_}")
    print(f"  Features ({len(bundle['features'])}): {bundle['features']}")
 
    # Prepare input
    RAW_COLS = [
        'acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z',
        'orientation_qx','orientation_qy','orientation_qz','orientation_qw',
        'emg_muscle1','emg_muscle2','emg_muscle3','emg_muscle4',
        'heel_pressure','midfoot_pressure','forefoot_pressure','tibia_bone_force',
    ]
 
    if args.csv:
        df_input = pd.read_csv(args.csv)
        print(f"\n  Input: {args.csv}  ({len(df_input)} rows)")
 
    elif args.json:
        data = json.loads(args.json)
        df_input = pd.DataFrame([data])
        print(f"\n  Input: single JSON sample")
 
    elif args.demo:
        # Generate a synthetic flat-foot-like sample
        np.random.seed(0)
        demo = {
            'acc_x': 0.50, 'acc_y': 0.13, 'acc_z': 8.79,
            'gyro_x': -0.31, 'gyro_y': -0.69, 'gyro_z': 0.17,
            'orientation_qx': -0.66, 'orientation_qy': -0.49,
            'orientation_qz': 0.34,  'orientation_qw': -0.82,
            'emg_muscle1': 0.045, 'emg_muscle2': 0.077,
            'emg_muscle3': 0.059, 'emg_muscle4': 0.063,
            # High midfoot pressure → flat foot
            'heel_pressure': 140.0, 'midfoot_pressure': 170.0, 'forefoot_pressure': 90.0,
            'tibia_bone_force': 1682.0,
        }
        df_input = pd.DataFrame([demo])
        print(f"\n  Input: demo sample (synthetic flat-foot-like reading)")
        print(f"    heel={demo['heel_pressure']}N  midfoot={demo['midfoot_pressure']}N  forefoot={demo['forefoot_pressure']}N")
 
    else:
        parser.print_help()
        raise SystemExit(
            "\n  Error: provide --csv, --json, or --demo"
        )
 
    # Run prediction
    results = run_full_prediction(bundle, df_input, save_stl=not args.no_stl)
 
    for r in results:
        print_result(r)
 
    # Summary
    from collections import Counter
    counts = Counter(r['foot_type'] for r in results)
    print(f"\n  Summary — {len(results)} sample(s) processed:")
    for ft, cnt in counts.items():
        print(f"    {ft:12s} : {cnt}")
    print()
