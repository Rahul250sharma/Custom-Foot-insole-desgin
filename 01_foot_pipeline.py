"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        PLANTAR PRESSURE DEEP LEARNING PIPELINE — STEP 1                    ║
║        Data Loading → Label Engineering → DL Training → STL Generation     ║
╚══════════════════════════════════════════════════════════════════════════════╝
 
Dataset:  wearable_sensor_musculoskeletal_dataset.csv
Columns:  acc_x/y/z, gyro_x/y/z, orientation (qx/qy/qz/qw),
          emg_muscle1-4, heel_pressure, midfoot_pressure,
          forefoot_pressure, tibia_bone_force
 
Pipeline steps:
  1. Load dataset & engineer foot-type labels via Arch Index
  2. Build features + train MLP deep learning classifier
  3. Compute Center of Pressure (CoP) per sample
  4. Convert pressure maps → height maps → binary STL insoles
  5. Save all artifacts (model.pkl, stats.json, df_labeled.csv)
 
Requirements:
  pip install numpy pandas scikit-learn matplotlib
"""
 
import numpy as np
import pandas as pd
import pickle
import struct
import json
import warnings
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
 
warnings.filterwarnings('ignore')
np.random.seed(42)
 
# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  — edit paths here
# ──────────────────────────────────────────────────────────────────────────────
CSV_PATH      = "/mnt/c/Users/LENOVO/Downloads/wearable_sensor_musculoskeletal_dataset.csv"   # input dataset
OUTPUT_DIR    = 'BM_Results'   

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created directory: {OUTPUT_DIR}")                                           # output folder
 
# Arch Index thresholds (Cavanagh & Rodgers 1987, literature standard)
FLAT_THRESHOLD   = 0.26   # arch_index > 0.26  → Flat Foot
CAVUS_THRESHOLD  = 0.19   # arch_index < 0.19  → Cavus Foot
# Normal: 0.19 ≤ arch_index ≤ 0.26
 
# MLP architecture
HIDDEN_LAYERS    = (128, 64, 32)
MAX_ITER         = 300
LEARNING_RATE    = 0.001
BATCH_SIZE       = 32
 
# STL generation
INSOLE_GRID      = 40          # grid resolution (cells)
CELL_SIZE_MM     = 3.0         # mm per cell
BASE_THICKNESS   = 5.0         # mm — base insole thickness
MAX_ARCH_HEIGHT  = 8.0         # mm — arch support peak (flat foot)
MAX_HEEL_HEIGHT  = 6.0         # mm — heel cushion peak (cavus foot)
MAX_FORE_HEIGHT  = 5.0         # mm — forefoot cushion (cavus foot)
NORMAL_EXTRA     = 1.5         # mm — light cushion for normal foot
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATASET & LABEL ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 — Loading dataset and engineering labels")
print("=" * 60)
 
df = pd.read_csv(CSV_PATH)
print(f"  Dataset shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")
 
# ── Derived pressure features ─────────────────────────────────────────────────
df['total_pressure']  = df['heel_pressure'] + df['midfoot_pressure'] + df['forefoot_pressure']
df['heel_ratio']      = df['heel_pressure']     / df['total_pressure']
df['mid_ratio']       = df['midfoot_pressure']  / df['total_pressure']
df['fore_ratio']      = df['forefoot_pressure'] / df['total_pressure']
 
# Arch Index = midfoot / (heel + forefoot)
# Clinically validated metric for foot arch classification
df['arch_index']      = df['midfoot_pressure']  / (df['heel_pressure'] + df['forefoot_pressure'])
 
 
def classify_foot(row):
    """
    Classify foot type using Arch Index.
 
    Clinical references:
      Flat Foot  (Pes Planus)  : high midfoot load  → arch_index > 0.26
      Cavus Foot (Pes Cavus)   : low midfoot load   → arch_index < 0.19
      Normal                   : balanced arch      → 0.19 ≤ AI ≤ 0.26
    """
    ai = row['arch_index']
    if ai > FLAT_THRESHOLD:
        return 'Flat Foot'
    elif ai < CAVUS_THRESHOLD:
        return 'Cavus Foot'
    else:
        return 'Normal'
 
 
df['foot_type'] = df.apply(classify_foot, axis=1)
 
print("\n  Label distribution:")
for label, count in df['foot_type'].value_counts().items():
    pct = count / len(df) * 100
    bar = '█' * int(pct / 2)
    print(f"    {label:12s} : {count:5d} samples  ({pct:.1f}%)  {bar}")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING & TRAIN/TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2 — Feature engineering & train/test split")
print("=" * 60)
 
FEATURE_COLS = [
    # IMU — inertial measurement unit
    'acc_x', 'acc_y', 'acc_z',
    'gyro_x', 'gyro_y', 'gyro_z',
    # Pressure zones
    'heel_pressure', 'midfoot_pressure', 'forefoot_pressure',
    # Derived pressure ratios
    'heel_ratio', 'mid_ratio', 'fore_ratio', 'arch_index',
    # Electromyography
    'emg_muscle1', 'emg_muscle2', 'emg_muscle3', 'emg_muscle4',
    # Bone loading
    'tibia_bone_force',
]
 
X = df[FEATURE_COLS].values
 
# Encode string labels → integers
le = LabelEncoder()
y  = le.fit_transform(df['foot_type'])
CLASS_NAMES = le.classes_
print(f"  Classes: {CLASS_NAMES}")
print(f"  Feature matrix shape: {X.shape}")
 
# Standardise features (zero mean, unit variance)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — DEEP LEARNING MODEL  (Multi-Layer Perceptron)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3 — Training Deep Learning MLP Model")
print("=" * 60)
print(f"  Architecture : Input({len(FEATURE_COLS)}) → 128 → 64 → 32 → Output({len(CLASS_NAMES)})")
print(f"  Activation   : ReLU")
print(f"  Optimizer    : Adam  (lr={LEARNING_RATE})")
print(f"  Batch size   : {BATCH_SIZE}")
print(f"  Max epochs   : {MAX_ITER}  (early stopping enabled)")
 
model = MLPClassifier(
    hidden_layer_sizes  = HIDDEN_LAYERS,
    activation          = 'relu',
    solver              = 'adam',
    max_iter            = MAX_ITER,
    learning_rate_init  = LEARNING_RATE,
    batch_size          = BATCH_SIZE,
    random_state        = 42,
    verbose             = False,
    early_stopping      = True,
    validation_fraction = 0.15,
)
model.fit(X_train, y_train)
 
y_pred = model.predict(X_test)
acc    = (y_pred == y_test).mean()
print(f"\n  ✓ Test Accuracy : {acc * 100:.1f}%")
print(f"  ✓ Epochs trained: {len(model.loss_curve_)}")
print(f"  ✓ Best val loss : {min(model.loss_curve_):.4f}")
print()
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — CENTER OF PRESSURE (CoP) CALCULATION
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 4 — Computing Center of Pressure (CoP)")
print("=" * 60)
 
def compute_cop(row):
    """
    Compute 2D Center of Pressure (normalised 0–1).
 
    Foot axis (Y):
      0.0 = Heel region
      0.5 = Midfoot / Arch region
      1.0 = Forefoot / Toe region
 
    Lateral axis (X):
      0 = Lateral (outer edge)
      1 = Medial  (inner edge / arch side)
 
    The lateral component is estimated from the mid_ratio:
      - High mid_ratio (flat foot) → CoP shifts medially
      - Low  mid_ratio (cavus foot)→ CoP shifts laterally
    """
    total = row['total_pressure']
    cop_y = (
        row['heel_pressure']     * 0.0 +
        row['midfoot_pressure']  * 0.5 +
        row['forefoot_pressure'] * 1.0
    ) / total
 
    # Lateral CoP: baseline 0.5, shifted by deviation from neutral mid_ratio (0.22)
    cop_x = 0.5 + (row['mid_ratio'] - 0.22) * 2.0
    cop_x = float(np.clip(cop_x, 0.05, 0.95))
    return cop_x, cop_y
 
 
df['cop_x'], df['cop_y'] = zip(*df.apply(compute_cop, axis=1))
 
for ft in CLASS_NAMES:
    sub = df[df['foot_type'] == ft]
    print(f"  {ft:12s} → mean CoP: ({sub['cop_x'].mean():.3f}, {sub['cop_y'].mean():.3f})")
 
print("""
  Gait interpretation:
    Flat Foot  : CoP shifts medially (overpronation → plantar fasciitis risk)
    Cavus Foot : CoP shifts laterally (supination   → ankle instability risk)
    Normal     : CoP remains central (balanced gait)
""")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — PRESSURE MAP → HEIGHT MAP
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 5 — Generating orthotic height maps")
print("=" * 60)
 
def pressure_to_heightmap(heel_p, mid_p, fore_p, foot_type, grid_size=INSOLE_GRID):
    """
    Convert foot pressure readings into a 2D orthotic height map.
 
    The grid represents the insole surface viewed from below:
      - Row 0   = heel end
      - Row N-1 = toe end
      - Column  = width (left to right)
 
    The foot mask is shaped elliptically:
      - Narrower at heel, wider at forefoot
 
    Orthotic logic per foot type:
      Flat Foot  → Medial arch support peak at midfoot centre
      Cavus Foot → Heel + forefoot shock absorption pads
      Normal     → Thin uniform cushioning layer
    """
    hm = np.zeros((grid_size, grid_size), dtype=np.float32)
    cx = grid_size // 2
 
    # ── Build foot-shaped mask + base thickness ──────────────────────────────
    for i in range(grid_size):
        for j in range(grid_size):
            norm_y = i / grid_size              # 0 = heel, 1 = toe
            width_factor = 0.3 + 0.3 * norm_y  # foot widens toward forefoot
            if abs(j - cx) < cx * width_factor:
                hm[i, j] = BASE_THICKNESS
 
    # ── Add type-specific orthotic support ──────────────────────────────────
    for i in range(grid_size):
        for j in range(grid_size):
            if hm[i, j] == 0:
                continue
            norm_y = i / grid_size
            norm_x = j / grid_size
 
            if foot_type == 'Flat Foot':
                # Raised medial arch: peak at (0.5, 0.5) in normalised coords
                if 0.35 < norm_y < 0.65 and 0.4 < norm_x < 0.65:
                    dist = np.sqrt((norm_y - 0.5) ** 2 + (norm_x - 0.5) ** 2)
                    hm[i, j] += max(0.0, MAX_ARCH_HEIGHT * (1.0 - dist / 0.2))
 
            elif foot_type == 'Cavus Foot':
                # Heel cushion
                heel_dist = np.sqrt((norm_y - 0.10) ** 2 + (norm_x - 0.5) ** 2)
                hm[i, j] += max(0.0, MAX_HEEL_HEIGHT * (1.0 - heel_dist / 0.2))
                # Forefoot cushion
                fore_dist = np.sqrt((norm_y - 0.85) ** 2 + (norm_x - 0.5) ** 2)
                hm[i, j] += max(0.0, MAX_FORE_HEIGHT * (1.0 - fore_dist / 0.25))
 
            else:  # Normal
                hm[i, j] += NORMAL_EXTRA
 
    return hm
 
 
# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — HEIGHT MAP → BINARY STL FILE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 6 — Generating 3D-printable STL files")
print("=" * 60)
 
def heightmap_to_stl_binary(hm, filename, scale_xy=CELL_SIZE_MM):
    """
    Convert a 2D height map array into a binary STL file.
 
    Each 2×2 cell of the grid becomes two triangles on the top surface.
    Zero-height cells (outside foot mask) are skipped.
 
    STL format: binary, 80-byte header + uint32 triangle count +
                N × (float32 normal[3] + float32 v0[3] + v1[3] + v2[3] + uint16 attr)
 
    Args:
        hm       : 2D numpy array — height in mm
        filename : output .stl path
        scale_xy : mm per grid cell (default CELL_SIZE_MM)
 
    Returns:
        int — number of triangles written
    """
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
            # Skip cells entirely outside foot mask
            if hm[i, j] == 0 and hm[i+1, j] == 0 and hm[i, j+1] == 0 and hm[i+1, j+1] == 0:
                continue
            # Four corners of quad
            p00 = [j * scale_xy,       i * scale_xy,       float(hm[i,   j  ])]
            p10 = [(j+1) * scale_xy,   i * scale_xy,       float(hm[i,   j+1])]
            p01 = [j * scale_xy,       (i+1) * scale_xy,   float(hm[i+1, j  ])]
            p11 = [(j+1) * scale_xy,   (i+1) * scale_xy,   float(hm[i+1, j+1])]
            # Split quad into 2 triangles
            triangles.append((p00, p10, p11))
            triangles.append((p00, p11, p01))
 
    # Write binary STL
    with open(filename, 'wb+') as f:
        header = b'Orthotic Insole - Foot Analysis Pipeline' + b'\x00' * 40
        f.write(header[:80])
        f.write(struct.pack('<I', len(triangles)))
        for p0, p1, p2 in triangles:
            n = tri_normal(p0, p1, p2)
            f.write(struct.pack('<fff', *n))
            for p in [p0, p1, p2]:
                f.write(struct.pack('<fff', *p))
            f.write(struct.pack('<H', 0))   # attribute byte count
 
    return len(triangles)
 
 
insole_heightmaps = {}
for ft in ['Flat Foot', 'Cavus Foot', 'Normal']:
    sample = df[df['foot_type'] == ft].iloc[0]
    hm     = pressure_to_heightmap(
        sample['heel_pressure'],
        sample['midfoot_pressure'],
        sample['forefoot_pressure'],
        ft,
    )
    insole_heightmaps[ft] = hm
 
    stl_name = f"{OUTPUT_DIR}/insole_{ft.replace(' ', '_')}.stl"
    n_tri    = heightmap_to_stl_binary(hm, stl_name)
    print(f"  ✓ {ft:12s}  →  {stl_name}  ({n_tri} triangles, max height: {hm.max():.1f}mm)")
 
print("""
  3D Print recommendations:
    Material  : TPU (flexible, Shore 85A–95A) for wearable comfort
    Layer     : 0.2 mm
    Infill    : 30–40% gyroid for cushioning
    Slicer    : Cura / PrusaSlicer — import .stl directly
""")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# SAVE ALL ARTIFACTS
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("SAVING ARTIFACTS")
print("=" * 60)
 
# Trained model + preprocessing objects
with open(f'{OUTPUT_DIR}/model.pkl', 'wb+') as f:
    pickle.dump({
        'model':    model,
        'scaler':   scaler,
        'le':       le,
        'features': FEATURE_COLS,
    }, f)
print(f"  ✓ model.pkl  (use load_and_predict.py for inference)")
 
# Training loss + confusion matrix
np.save(f'{OUTPUT_DIR}/loss_curve.npy',       np.array(model.loss_curve_))
np.save(f'{OUTPUT_DIR}/confusion_matrix.npy', confusion_matrix(y_test, y_pred))
 
# Labeled dataframe
df.to_csv(f'{OUTPUT_DIR}/df_labeled.csv', index=False)
print(f"  ✓ df_labeled.csv  ({len(df)} rows, labels + CoP added)")
 
# Stats for visualization script
stats = {
    'accuracy':   float(acc),
    'class_names': CLASS_NAMES.tolist(),
    'label_dist':  df['foot_type'].value_counts().to_dict(),
    'report':      classification_report(
                       y_test, y_pred,
                       target_names=CLASS_NAMES,
                       output_dict=True
                   ),
}
with open(f'{OUTPUT_DIR}/stats.json', 'w+') as f:
    json.dump(stats, f, indent=2)
print(f"  ✓ stats.json")
 
print(f"\n  Pipeline complete!  Accuracy: {acc * 100:.1f}%")
print("  Run  02_visualize.py  to generate full dashboard plots.")
