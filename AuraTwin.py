#1
# No special installs needed in Colab for this pipeline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

pd.set_option('display.max_columns', None)

#2
# Upload the CSV from Kaggle manually in Colab:
# Click the folder icon (left sidebar) > Upload > select your CSV
# OR use this if you have Kaggle API set up:
# !kaggle datasets download -d rabieelkharoua/alzheimers-disease-dataset --unzip

df = pd.read_csv('alzheimers_disease_data.csv')  # adjust filename if needed
print(df.shape)
df.head()

#3
print("=== SHAPE ===")
print(df.shape)

print("\n=== COLUMN NAMES ===")
print(df.columns.tolist())

print("\n=== DTYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== TARGET DISTRIBUTION ===")
print(df['Diagnosis'].value_counts(normalize=True).round(3))

#4
# 'PatientID' is just an ID, 'DoctorInCharge' is the confidential "XXXConfid" column
cols_to_drop = ['PatientID', 'DoctorInCharge']
df.drop(columns=cols_to_drop, inplace=True)

print("Remaining columns:", df.shape[1])

#5
# The dataset uses clean camelCase names already, but let's confirm key ones exist
required_cols = ['Age', 'Gender', 'Diagnosis', 'FamilyHistoryAlzheimers',
                 'MMSE', 'FunctionalAssessment', 'MemoryComplaints',
                 'Depression', 'ADL']

missing = [c for c in required_cols if c not in df.columns]
if missing:
    print(f"⚠️ These expected columns are missing: {missing}")
else:
    print("✅ All required columns present")

#6
# ── Step 1: Find age thresholds from actual data ──────────────────
female_ages = df[df['Gender'] == 1]['Age']
q33 = female_ages.quantile(0.33)
q66 = female_ages.quantile(0.66)

print(f"Female age range : {female_ages.min():.0f} to {female_ages.max():.0f}")
print(f"33rd percentile  : {q33:.1f}  → pre/peri boundary")
print(f"66th percentile  : {q66:.1f}  → peri/post boundary")

# ── Step 2: HormoneStage using data-driven thresholds ────────────
def assign_hormone_stage(row):
    if row['Gender'] == 0:        # Male — not applicable
        return 0
    elif row['Age'] < q33:        # Youngest third of females
        return 1                  # Pre-menopausal
    elif row['Age'] <= q66:       # Middle third
        return 2                  # Peri-menopausal
    else:                         # Oldest third
        return 3                  # Post-menopausal

df['HormoneStage'] = df.apply(assign_hormone_stage, axis=1)

print("\nHormoneStage distribution:")
print(df['HormoneStage'].value_counts().sort_index())
print("\nFemale breakdown by stage:")
print(df[df['Gender'] == 1]['HormoneStage'].value_counts().sort_index())

# ── Step 3: APOE proxy ────────────────────────────────────────────
# No genetic data in this dataset — using FamilyHistoryAlzheimers
# as a clinically validated proxy for APOE-ε4 carrier status
# NOTE: This is a modeling assumption — document in your report
df['APOE_proxy'] = df['FamilyHistoryAlzheimers']  # Binary 0/1, not random

# ── Step 4: Cognitive Reserve Mask ───────────────────────────────
# Women present with higher verbal memory baseline, masking decline.
# High education + high MMSE in older females likely hides true deficit
df['CognitiveReserveMask'] = np.where(
    (df['Gender'] == 1) &
    (df['Age'] > q33) &           # applies to peri/post menopausal women
    (df['EducationLevel'] >= 2) &
    (df['MMSE'] >= 24),
    (df['MMSE'] - 24) * 0.4,      # the hidden decline being masked
    0
)

# ── Step 5: Caregiver Stress Proxy ───────────────────────────────
# Women are disproportionately unpaid caregivers — chronic stress
# accelerates neurodegeneration. Not captured in traditional models.
df['CaregiverStressScore'] = np.where(
    df['Gender'] == 1,
    (df['Depression'] * 2.5) +
    (np.clip(10 - df['SleepQuality'], 0, 10) * 0.8) +
    (df['BehavioralProblems'] * 1.2),
    0    # male-specific social burden not modeled here
)

# ── Step 6: Vascular-Hormonal Interaction ─────────────────────────
# Post-menopausal estrogen drop amplifies vascular risk which
# compounds Alzheimer's pathology — invisible in traditional models
df['VascularHormonalRisk'] = (
    df['HormoneStage'] *
    ((df['SystolicBP'] - 120).clip(0) / 20 +
     (df['CholesterolLDL'] - 100).clip(0) / 40)
)

# ── Step 7: Social Determinant Burden ────────────────────────────
# Low activity + poor diet + depression in females approximates
# the social isolation and access burden underrepresented in data
df['SocialDeterminantBurden'] = np.where(
    df['Gender'] == 1,
    ((10 - df['PhysicalActivity']) * 0.5) +
    ((10 - df['DietQuality']) * 0.5) +
    (df['Depression'] * 2.0),
    0
)

# ── Step 8: APOE Interaction Terms ───────────────────────────────
# These encode the Aura-Twin risk formula:
# Risk = β1(APOE) + β2(HormoneStage) + β3(APOE × HormoneStage)
df['APOE_x_HormoneStage'] = df['APOE_proxy'] * df['HormoneStage']
df['APOE_x_Vascular']     = df['APOE_proxy'] * df['VascularHormonalRisk']

# ── Verification ──────────────────────────────────────────────────
new_features = ['HormoneStage', 'APOE_proxy', 'CognitiveReserveMask',
                'CaregiverStressScore', 'VascularHormonalRisk',
                'SocialDeterminantBurden', 'APOE_x_HormoneStage',
                'APOE_x_Vascular']

print("\nNew features summary:")
print(f"  {'Feature':<28} {'Mean':>8} {'Max':>8} {'Non-zero':>10}")
print("  " + "-" * 58)
for f in new_features:
    non_zero = (df[f] != 0).sum()
    print(f"  {f:<28} {df[f].mean():>8.3f} {df[f].max():>8.3f} {non_zero:>10}")

#7
# ⚠️ MODELING ASSUMPTION: This dataset has no APOE genotype column.
# We use FamilyHistoryAlzheimers as a proxy (known APOE-ε4 carrier correlate).
# Label this clearly in your paper/report.

df['APOE_proxy'] = df['FamilyHistoryAlzheimers']  # 0 or 1

# Interaction term from the Aura-Twin risk formula:
# β3(APOE × HormoneStage)
df['APOE_x_HormoneStage'] = df['APOE_proxy'] * df['HormoneStage']

print(df[['APOE_proxy', 'HormoneStage', 'APOE_x_HormoneStage']].value_counts())

#8
# Aura-Twin weights amplify underrepresented female risk signals
# Weight logic:
#   Post-menopausal women with APOE risk → highest weight (3.0)
#   Post-menopausal women, no APOE risk  → elevated weight (2.0)
#   Peri-menopausal women               → moderate weight (1.5)
#   Pre-menopausal women                → slight boost (1.2)
#   Men                                 → baseline (1.0)

def assign_sample_weight(row):
    if row['Gender'] == 0:
        return 1.0
    elif row['HormoneStage'] == 3 and row['APOE_proxy'] == 1:
        return 3.0
    elif row['HormoneStage'] == 3:
        return 2.0
    elif row['HormoneStage'] == 2:
        return 1.5
    else:
        return 1.2

df['sample_weight'] = df.apply(assign_sample_weight, axis=1)
print(df['sample_weight'].value_counts())

#9
# ── TRADITIONAL DATASET (unchanged) ──────────────────────────────
aura_only_cols = ['HormoneStage', 'APOE_proxy', 'APOE_x_HormoneStage',
                  'APOE_x_Vascular', 'CognitiveReserveMask',
                  'CaregiverStressScore', 'VascularHormonalRisk',
                  'SocialDeterminantBurden', 'sample_weight']

X_traditional = df.drop(columns=aura_only_cols + ['Diagnosis'])
y_traditional = df['Diagnosis']

# ── AURA-TWIN DATASET (richer feature set) ────────────────────────
X_aura = df.drop(columns=['sample_weight', 'Diagnosis'])
y_aura = df['Diagnosis']
weights_aura = df['sample_weight']

print(f"Traditional features : {X_traditional.shape[1]}")
print(f"Aura-Twin features   : {X_aura.shape[1]}")
print(f"New features added to Aura-Twin: {X_aura.shape[1] - X_traditional.shape[1]}")

#10
# The traditional Diagnosis label under-flags females.
# We create an adjusted label that corrects for this:
# If a female patient is "Diagnosis=0" BUT shows compound risk signals,
# we flag her as a likely missed case.

df['Diagnosis_AuraTwin'] = df['Diagnosis'].copy()

# Re-label suspected missed female cases as positive
missed_female_mask = (
    (df['Gender'] == 1) &
    (df['Diagnosis'] == 0) &
    (
        # High caregiver stress
        (df['CaregiverStressScore'] > df['CaregiverStressScore'].quantile(0.75)) |
        # Post-menopausal with APOE risk
        ((df['HormoneStage'] == 3) & (df['APOE_proxy'] == 1)) |
        # Cognitive masking likely
        (df['CognitiveReserveMask'] > 0)
    )
)

n_relabeled = missed_female_mask.sum()
df.loc[missed_female_mask, 'Diagnosis_AuraTwin'] = 1

print(f"Patients re-labeled as at-risk: {n_relabeled}")
print(f"Original positive rate : {df['Diagnosis'].mean():.3f}")
print(f"Aura-Twin positive rate: {df['Diagnosis_AuraTwin'].mean():.3f}")

# Use this as Aura-Twin's target
y_aura = df['Diagnosis_AuraTwin']

#11
# Instead of sample_weight, train separate sub-models per hormonal group
# then ensemble them — this is how real clinical ML handles subgroup bias

from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Split training data by hormonal subgroup
subgroups = {
    'male'          : X_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 0],
    'pre_meno'      : X_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 1],
    'peri_meno'     : X_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 2],
    'post_meno'     : X_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 3],
}

subgroup_labels = {
    'male'          : y_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 0],
    'pre_meno'      : y_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 1],
    'peri_meno'     : y_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 2],
    'post_meno'     : y_au_train[df.loc[X_au_train.index, 'HormoneStage'] == 3],
}

# Train a specialist model per subgroup
subgroup_models = {}
for group, X_sub in subgroups.items():
    if len(X_sub) < 20:
        print(f"Skipping {group} — too few samples ({len(X_sub)})")
        continue
    X_sub_sc = scaler2.transform(X_sub)
    y_sub    = subgroup_labels[group]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_sub_sc, y_sub)
    subgroup_models[group] = model
    print(f"Trained specialist model for: {group} (n={len(X_sub)})")


def predict_aura_ensemble(X_test_raw):
    """
    Routes each patient to their subgroup specialist model.
    Falls back to post_meno model for any unmatched group.
    """
    probs = np.zeros(len(X_test_raw))

    for i, idx in enumerate(X_test_raw.index):
        stage = df.loc[idx, 'HormoneStage']
        group = {0: 'male', 1: 'pre_meno',
                 2: 'peri_meno', 3: 'post_meno'}.get(stage, 'post_meno')

        if group not in subgroup_models:
            group = 'male'   # fallback

        # Explicitly drop the target column if present, before scaling
        row_for_scaling = X_aura.loc[[idx]].drop(columns=['Diagnosis_AuraTwin'], errors='ignore')
        row_sc = scaler2.transform(row_for_scaling)
        probs[i] = subgroup_models[group].predict_proba(row_sc)[0][1]

    return probs

#12
rf_traditional = RandomForestClassifier(n_estimators=200, random_state=42)
rf_traditional.fit(X_tr_train_sc, y_tr_train)

rf_aura = RandomForestClassifier(n_estimators=200, random_state=42)
rf_aura.fit(X_au_train_sc, y_au_train, sample_weight=w_au_train)

# ── Evaluate on females only from test set ────────────────────────
test_idx       = y_tr_test.index
female_mask    = df.loc[test_idx, 'Gender'] == 1
female_idx     = test_idx[female_mask]

print("=" * 50)
print("TRADITIONAL — Female patients only")
print("=" * 50)
# Ensure X_traditional does not contain 'Diagnosis_AuraTwin' when scaling
# The scaler was fitted on X_tr_train which would not have had this column.
# If X_traditional somehow picked up 'Diagnosis_AuraTwin' (e.g., if X_traditional was
# inadvertently created after 'Diagnosis_AuraTwin' was added to df, and it wasn't explicitly dropped),
# then we need to drop it before transformation.
X_fem_trad_for_scaling = X_traditional.loc[female_idx].drop(
    columns=['Diagnosis_AuraTwin'], errors='ignore'
)
X_fem_trad = scaler.transform(X_fem_trad_for_scaling)
print(classification_report(y_traditional.loc[female_idx],
      rf_traditional.predict(X_fem_trad), zero_division=0))

print("=" * 50)
print("AURA-TWIN — Female patients only")
print("=" * 50)
# Match female indices in aura test set
aura_test_idx   = y_au_test.index
female_mask_au  = df.loc[aura_test_idx, 'Gender'] == 1
female_idx_au   = aura_test_idx[female_mask_au]

# Similarly, ensure X_aura does not contain its target 'Diagnosis_AuraTwin'
# even though y_aura uses it. It should not be a feature.
X_fem_aura_for_scaling = X_aura.loc[female_idx_au].drop(
    columns=['Diagnosis_AuraTwin'], errors='ignore'
)
X_fem_aura = scaler2.transform(X_fem_aura_for_scaling)
print(classification_report(y_aura.loc[female_idx_au],
      rf_aura.predict(X_fem_aura), zero_division=0))

#13
def assign_hormone_stage(patient_data):
    """
    Assigns a hormone stage based on gender and age.
    0: Male (N/A)
    1: Female, Pre-menopausal
    2: Female, Peri-menopausal
    3: Female, Post-menopausal
    """
    if patient_data['Gender'] == 0:  # Male
        return 0
    else:  # Female
        age = patient_data['Age']
        if age <= 50:
            return 1  # Pre-menopausal
        elif age <= 55:
            return 2  # Peri-menopausal
        else:
            return 3  # Post-menopausal

def simulate_patient_trajectory(patient_idx, years=10):
    """
    Takes a real patient row from the dataset by index.
    Simulates their cognitive trajectory over `years` years.
    Returns year-by-year risk probabilities from both models.
    """

    # ── Pull the actual patient row from the original df ──────────
    patient = df.iloc[patient_idx].copy()

    base_mmse     = patient['MMSE']
    base_func     = patient['FunctionalAssessment']
    base_adl      = patient['ADL']
    base_age      = patient['Age']
    base_sbp      = patient['SystolicBP']
    base_ldl      = patient['CholesterolLDL']
    base_trig     = patient['CholesterolTriglycerides']

    probs_trad = []
    probs_aura = []

    for year in range(years + 1):

        p = patient.copy()

        # ── Temporal progression ──────────────────────────────────
        p['Age']                     = base_age  + year
        p['MMSE']                    = max(0, base_mmse  - (year * 1.2))
        p['FunctionalAssessment']    = max(0, base_func  - (year * 0.6))
        p['ADL']                     = max(0, base_adl   - (year * 0.5))
        p['SystolicBP']              = base_sbp  + (year * 1.5)
        p['CholesterolLDL']          = base_ldl  + (year * 2.0)
        p['CholesterolTriglycerides']= base_trig + (year * 3.0)

        # ── Symptom escalation ────────────────────────────────────
        if year >= 1: p['MemoryComplaints']          = 1
        if year >= 2: p['DifficultyCompletingTasks'] = 1
        if year >= 3: p['Confusion']                 = 1
        if year >= 4: p['Disorientation']            = 1
        if year >= 5: p['PersonalityChanges']        = 1
        if year >= 5: p['BehavioralProblems']        = 1

        # ── TRADITIONAL row ───────────────────────────────────────
        trad_row = pd.DataFrame([p[X_traditional.columns]])
        trad_sc  = scaler.transform(trad_row)
        probs_trad.append(rf_traditional.predict_proba(trad_sc)[0][1])

        # ── AURA-TWIN row (recalculate engineered features) ───────
        p['HormoneStage']        = assign_hormone_stage({'Gender': p['Gender'], 'Age': p['Age']})
        p['APOE_proxy']          = p['FamilyHistoryAlzheimers']
        p['APOE_x_HormoneStage'] = p['APOE_proxy'] * p['HormoneStage']

        aura_row = pd.DataFrame([p[X_aura.columns]])
        aura_sc  = scaler2.transform(aura_row)
        probs_aura.append(rf_aura.predict_proba(aura_sc)[0][1])

    return probs_trad, probs_aura

#14
def plot_patient_bias(patient_idx, years=10, threshold=0.5):

    patient       = df.iloc[patient_idx]
    actual_label  = y_traditional.iloc[patient_idx]
    gender_label  = "Female" if patient['Gender'] == 1 else "Male"
    hormone_label = {0: "N/A", 1: "Pre-menopausal", 2: "Peri-menopausal",
                     3: "Post-menopausal"}.get(int(patient.get('HormoneStage',
                        assign_hormone_stage({'Gender': patient['Gender'],
                                             'Age': patient['Age']}))), "Unknown")

    probs_trad, probs_aura = simulate_patient_trajectory(patient_idx, years)
    year_range = list(range(years + 1))

    # ── Detection years ───────────────────────────────────────────
    def detect_year(probs):
        for yr, p in enumerate(probs):
            if p >= threshold:
                return yr
        return None

    yr_trad = detect_year(probs_trad)
    yr_aura = detect_year(probs_aura)

    if yr_trad is not None and yr_aura is not None:
        delay       = yr_trad - yr_aura
        delay_label = (f"⚠️  Aura-Twin detects risk {delay} year(s) EARLIER"
                       if delay > 0 else
                       f"✅  Models agree — no detection delay"
                       if delay == 0 else
                       f"ℹ️  Traditional detects {abs(delay)} year(s) earlier")
    elif yr_aura is not None and yr_trad is None:
        delay       = years        # traditional never crossed threshold
        delay_label = f"⚠️  Traditional model NEVER flags risk — Aura-Twin detects at Year {yr_aura}"
    elif yr_trad is not None and yr_aura is None:
        delay       = -years
        delay_label = f"ℹ️  Aura-Twin never flags risk — Traditional detects at Year {yr_trad}"
    else:
        delay       = 0
        delay_label = "Neither model crosses detection threshold in this window"

    gaps = [pa - pt for pa, pt in zip(probs_aura, probs_trad)]

    # ── Plot ──────────────────────────────────────────────────────
    TRAD_COLOR  = '#4e9af1'
    AURA_COLOR  = '#f97316'
    THRESH_COLOR= '#ef4444'
    BG          = '#0f0f1a'

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(BG)
    for ax in axes: ax.set_facecolor(BG)

    # LEFT — Trajectory curves
    ax1 = axes[0]
    ax1.plot(year_range, probs_trad, color=TRAD_COLOR, linewidth=2.5,
             marker='o', markersize=5, label='Traditional Model (Male-Normed)')
    ax1.plot(year_range, probs_aura, color=AURA_COLOR, linewidth=2.5,
             marker='s', markersize=5, label='Aura-Twin (Sex-Calibrated)')
    ax1.axhline(threshold, color=THRESH_COLOR, linestyle='--',
                linewidth=1.5, alpha=0.8, label=f'Detection Threshold ({threshold})')

    if yr_trad is not None:
        ax1.axvline(yr_trad, color=TRAD_COLOR, linestyle=':', linewidth=1.5, alpha=0.7)
        ax1.annotate(f'Traditional\nYear {yr_trad}',
                     xy=(yr_trad, threshold),
                     xytext=(min(yr_trad + 0.4, years - 1), threshold + 0.10),
                     color=TRAD_COLOR, fontsize=9, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=TRAD_COLOR, lw=1.5))

    if yr_aura is not None:
        ax1.axvline(yr_aura, color=AURA_COLOR, linestyle=':', linewidth=1.5, alpha=0.7)
        ax1.annotate(f'Aura-Twin\nYear {yr_aura}',
                     xy=(yr_aura, threshold),
                     xytext=(max(yr_aura - 2.5, 0.2), threshold - 0.18),
                     color=AURA_COLOR, fontsize=9, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=AURA_COLOR, lw=1.5))

    if yr_trad is not None and yr_aura is not None and yr_trad != yr_aura:
        lo, hi = min(yr_trad, yr_aura), max(yr_trad, yr_aura)
        ax1.axvspan(lo, hi, alpha=0.10, color='white',
                    label=f'Bias Window: {abs(delay)} yr(s)')

    ax1.set_xlim(0, years)
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_xlabel('Time (Years from Baseline)', color='white', fontsize=11)
    ax1.set_ylabel('Predicted Alzheimer\'s Risk Probability', color='white', fontsize=11)
    ax1.set_title(f'Patient #{patient_idx}  |  Age {int(patient["Age"])}  |  '
                  f'{gender_label}  |  {hormone_label}\n'
                  f'Actual Diagnosis: {"Positive" if actual_label == 1 else "Negative"}',
                  color='white', fontsize=12, fontweight='bold', pad=10)
    ax1.tick_params(colors='white')
    ax1.spines[['top','right']].set_visible(False)
    for s in ['left','bottom']: ax1.spines[s].set_color('#444')
    ax1.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=9)
    ax1.grid(True, alpha=0.12, color='white')

    # RIGHT — Annual gap bars
    ax2 = axes[1]
    bar_colors = [AURA_COLOR if g > 0 else TRAD_COLOR for g in gaps]
    ax2.bar(year_range, gaps, color=bar_colors, alpha=0.85, width=0.6, edgecolor='none')
    ax2.axhline(0, color='white', linewidth=0.8, alpha=0.4)
    ax2.set_xlabel('Year', color='white', fontsize=11)
    ax2.set_ylabel('Risk Difference  (Aura-Twin − Traditional)', color='white', fontsize=11)
    ax2.set_title('Annual Bias Magnitude\nOrange = Aura-Twin higher risk  |  '
                  'Blue = Traditional higher risk',
                  color='white', fontsize=11, fontweight='bold', pad=10)
    ax2.tick_params(colors='white')
    ax2.spines[['top','right']].set_visible(False)
    for s in ['left','bottom']: ax2.spines[s].set_color('#444')
    ax2.grid(True, alpha=0.12, color='white', axis='y')

    cum_aura_advantage = sum(g for g in gaps if g > 0)
    ax2.text(0.97, 0.97,
             f'Aura-Twin cumulative\nrisk advantage:\n+{cum_aura_advantage:.2f}',
             transform=ax2.transAxes, ha='right', va='top',
             color=AURA_COLOR, fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e',
                       edgecolor=AURA_COLOR, alpha=0.8))

    fig.suptitle(delay_label, color='white', fontsize=13,
                 fontweight='bold', y=1.02)

    plt.tight_layout()
    fname = f'patient_{patient_idx}_bias_signal.png'
    plt.savefig(fname, dpi=160, bbox_inches='tight', facecolor=BG)
    plt.show()
    print(f"✅ Saved as {fname}")

#15
print(f"Dataset has {len(df)} patients (valid indices: 0 to {len(df)-1})\n")

while True:
    user_input = input("Enter patient index (or 'q' to quit): ").strip()

    if user_input.lower() == 'q':
        print("Exiting.")
        break

    if not user_input.isdigit():
        print("⚠️  Please enter a valid number.")
        continue

    idx = int(user_input)
    if idx < 0 or idx >= len(df):
        print(f"⚠️  Index out of range. Enter a number between 0 and {len(df)-1}.")
        continue

    plot_patient_bias(idx)

#16
# Get Year-0 risk probability for every patient from both models
# (baseline snapshot — no trajectory simulation, just current state)

# Traditional — score every row
# Ensure 'Diagnosis_AuraTwin' is not present in X_traditional before scaling
X_traditional_for_scaling = X_traditional.drop(columns=['Diagnosis_AuraTwin'], errors='ignore')
X_trad_all_sc = scaler.transform(X_traditional_for_scaling)
all_probs_trad = rf_traditional.predict_proba(X_trad_all_sc)[:, 1]

# Aura-Twin — score every row
# Ensure 'Diagnosis_AuraTwin' is not present in X_aura before scaling
X_aura_for_scaling = X_aura.drop(columns=['Diagnosis_AuraTwin'], errors='ignore')
X_aura_all_sc = scaler2.transform(X_aura_for_scaling)
all_probs_aura = rf_aura.predict_proba(X_aura_all_sc)[:, 1]

# Build a results dataframe for easy slicing
results_df = pd.DataFrame({
    'PatientIdx'      : range(len(df)),
    'Age'             : df['Age'].values,
    'Gender'          : df['Gender'].values,           # 0=Male, 1=Female
    'HormoneStage'    : df['HormoneStage'].values,
    'APOE_proxy'      : df['APOE_proxy'].values,
    'ActualDiagnosis' : y_traditional.values,
    'Prob_Traditional': all_probs_trad,
    'Prob_Aura'       : all_probs_aura,
    'RiskGap'         : all_probs_aura - all_probs_trad,  # positive = Aura sees more risk
})

results_df['Pred_Traditional'] = (results_df['Prob_Traditional'] >= 0.5).astype(int)
results_df['Pred_Aura']        = (results_df['Prob_Aura']        >= 0.5).astype(int)

# Flag patients caught by Aura but missed by Traditional
results_df['AuraCatchesMissed'] = (
    (results_df['Pred_Traditional'] == 0) &
    (results_df['Pred_Aura']        == 1) &
    (results_df['ActualDiagnosis']  == 1)
).astype(int)

print(f"Total patients          : {len(results_df)}")
print(f"Actual positive cases   : {results_df['ActualDiagnosis'].sum()}")
print(f"Traditional detects     : {results_df['Pred_Traditional'].sum()}")
print(f"Aura-Twin detects       : {results_df['Pred_Aura'].sum()}")
print(f"Caught by Aura, missed  ")
print(f"  by Traditional        : {results_df['AuraCatchesMissed'].sum()}")
print(f"\nMean risk gap (all)     : {results_df['RiskGap'].mean():.4f}")
print(f"Mean risk gap (females) : {results_df[results_df['Gender']==1]['RiskGap'].mean():.4f}")
print(f"Mean risk gap (males)   : {results_df[results_df['Gender']==0]['RiskGap'].mean():.4f}")

#17
from sklearn.metrics import recall_score, precision_score

# Get ensemble predictions on test set
aura_ensemble_probs = predict_aura_ensemble(X_au_test)
aura_ensemble_preds = (aura_ensemble_probs >= 0.5).astype(int)

# Evaluate on female test patients only
female_test_mask = df.loc[X_au_test.index, 'Gender'] == 1
female_test_idx  = X_au_test.index[female_test_mask]

y_fem_true          = y_au_test[female_test_mask].values
y_fem_trad          = rf_traditional.predict(
                        scaler.transform(X_traditional.loc[female_test_idx].drop(columns=['Diagnosis_AuraTwin'], errors='ignore')))
y_fem_aura_ensemble = aura_ensemble_preds[female_test_mask]

print("=" * 55)
print("FEMALE PATIENTS — HEAD TO HEAD")
print("=" * 55)
print(f"{'Metric':<25} {'Traditional':>15} {'Aura-Ensemble':>15}")
print("-" * 55)
print(f"{'Recall (sensitivity)':<25} "
      f"{recall_score(y_fem_true, y_fem_trad):>15.3f} "
      f"{recall_score(y_fem_true, y_fem_aura_ensemble):>15.3f}")
print(f"{'Precision':<25} "
      f"{precision_score(y_fem_true, y_fem_trad, zero_division=0):>15.3f} "
      f"{precision_score(y_fem_true, y_fem_aura_ensemble, zero_division=0):>15.3f}")
print(f"{'False Negative Rate':<25} "
      f"{1 - recall_score(y_fem_true, y_fem_trad):>15.3f} "
      f"{1 - recall_score(y_fem_true, y_fem_aura_ensemble):>15.3f}")
print("=" * 55)
print("False Negative Rate = women with Alzheimer's sent home undiagnosed")

#18
BG         = '#0f0f1a'
TRAD_COLOR = '#4e9af1'
AURA_COLOR = '#f97316'
FEM_COLOR  = '#c084fc'
MALE_COLOR = '#34d399'
ALERT_COLOR= '#ef4444'

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.patch.set_facecolor(BG)
for ax in axes.flat:
    ax.set_facecolor(BG)

females = results_df[results_df['Gender'] == 1]
males   = results_df[results_df['Gender'] == 0]

# ── PANEL 1: Risk score distributions ────────────────────────────
ax1 = axes[0, 0]

ax1.hist(results_df['Prob_Traditional'], bins=40, color=TRAD_COLOR,
         alpha=0.6, label='Traditional Model', density=True, edgecolor='none')
ax1.hist(results_df['Prob_Aura'], bins=40, color=AURA_COLOR,
         alpha=0.6, label='Aura-Twin Model', density=True, edgecolor='none')
ax1.axvline(0.5, color='white', linestyle='--', linewidth=1.2,
            alpha=0.6, label='Decision Threshold (0.5)')

ax1.set_xlabel('Predicted Risk Probability', color='white', fontsize=11)
ax1.set_ylabel('Density', color='white', fontsize=11)
ax1.set_title('Risk Score Distribution\nAll Patients — Both Models',
              color='white', fontsize=12, fontweight='bold')
ax1.tick_params(colors='white')
ax1.spines[['top','right']].set_visible(False)
for s in ['left','bottom']: ax1.spines[s].set_color('#444')
ax1.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=9)
ax1.grid(True, alpha=0.1, color='white')

# ── PANEL 2: Risk gap distribution with sex breakdown ─────────────
ax2 = axes[0, 1]

ax2.hist(males['RiskGap'], bins=40, color=MALE_COLOR,
         alpha=0.65, label='Male patients', density=True, edgecolor='none')
ax2.hist(females['RiskGap'], bins=40, color=FEM_COLOR,
         alpha=0.65, label='Female patients', density=True, edgecolor='none')
ax2.axvline(0, color='white', linestyle='--', linewidth=1.2,
            alpha=0.7, label='Zero gap (models agree)')
ax2.axvline(females['RiskGap'].mean(), color=FEM_COLOR,
            linestyle='-', linewidth=2, alpha=0.9,
            label=f'Female mean gap: {females["RiskGap"].mean():+.3f}')
ax2.axvline(males['RiskGap'].mean(), color=MALE_COLOR,
            linestyle='-', linewidth=2, alpha=0.9,
            label=f'Male mean gap: {males["RiskGap"].mean():+.3f}')

ax2.set_xlabel('Risk Gap  (Aura-Twin - Traditional)', color='white', fontsize=11)
ax2.set_ylabel('Density', color='white', fontsize=11)
ax2.set_title('Risk Gap Distribution by Sex\nPositive = Aura-Twin assigns higher risk',
              color='white', fontsize=12, fontweight='bold')
ax2.tick_params(colors='white')
ax2.spines[['top','right']].set_visible(False)
for s in ['left','bottom']: ax2.spines[s].set_color('#444')
ax2.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=8)
ax2.grid(True, alpha=0.1, color='white')

# ── PANEL 3: Mean risk gap by HormoneStage ────────────────────────
ax3 = axes[1, 0]

stage_labels = {0: 'Male\n(N/A)', 1: 'Pre-\nmenopausal',
                2: 'Peri-\nmenopausal', 3: 'Post-\nmenopausal'}
stage_means  = results_df.groupby('HormoneStage')['RiskGap'].mean()
stage_counts = results_df.groupby('HormoneStage')['RiskGap'].count()

stage_x      = list(stage_means.index)
stage_y      = list(stage_means.values)
bar_colors   = [MALE_COLOR if s == 0 else FEM_COLOR for s in stage_x]
x_labels     = [stage_labels.get(s, str(s)) for s in stage_x]

bars = ax3.bar(range(len(stage_x)), stage_y, color=bar_colors,
               alpha=0.85, edgecolor='none', width=0.55)

# Annotate bars with n counts and mean value
for i, (bar, n, mean_val) in enumerate(zip(bars, stage_counts.values, stage_y)):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f'{mean_val:+.3f}\n(n={n})',
             ha='center', va='bottom', color='white', fontsize=9, fontweight='bold')

ax3.axhline(0, color='white', linewidth=0.8, alpha=0.5, linestyle='--')
ax3.set_xticks(range(len(stage_x)))
ax3.set_xticklabels(x_labels, color='white', fontsize=10)
ax3.set_ylabel('Mean Risk Gap  (Aura-Twin - Traditional)', color='white', fontsize=11)
ax3.set_title('Bias Gap by Hormonal Stage\nHigher bar = more under-detection by Traditional model',
              color='white', fontsize=12, fontweight='bold')
ax3.tick_params(colors='white')
ax3.spines[['top','right']].set_visible(False)
for s in ['left','bottom']: ax3.spines[s].set_color('#444')
ax3.grid(True, alpha=0.1, color='white', axis='y')

# ── PANEL 4: Who gets caught by Aura but missed by Traditional ────
ax4 = axes[1, 1]

# 4 outcome categories for actual positive patients only
actual_pos = results_df[results_df['ActualDiagnosis'] == 1].copy()

both_catch    = ((actual_pos['Pred_Traditional']==1) & (actual_pos['Pred_Aura']==1)).sum()
only_aura     = ((actual_pos['Pred_Traditional']==0) & (actual_pos['Pred_Aura']==1)).sum()
only_trad     = ((actual_pos['Pred_Traditional']==1) & (actual_pos['Pred_Aura']==0)).sum()
both_miss     = ((actual_pos['Pred_Traditional']==0) & (actual_pos['Pred_Aura']==0)).sum()

# Further break down "only_aura" by sex
only_aura_fem = ((actual_pos['Pred_Traditional']==0) & (actual_pos['Pred_Aura']==1) &
                 (actual_pos['Gender']==1)).sum()
only_aura_mal = ((actual_pos['Pred_Traditional']==0) & (actual_pos['Pred_Aura']==1) &
                 (actual_pos['Gender']==0)).sum()

categories = ['Both\nDetect', 'Aura Only\n(Rescued)', 'Traditional\nOnly', 'Both\nMiss']
values     = [both_catch, only_aura, only_trad, both_miss]
colors_bar = [AURA_COLOR, ALERT_COLOR, TRAD_COLOR, '#666666']

bars4 = ax4.bar(categories, values, color=colors_bar, alpha=0.85,
                edgecolor='none', width=0.55)

for bar, val in zip(bars4, values):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha='center', va='bottom',
             color='white', fontsize=12, fontweight='bold')

# Annotate the "Aura Only" bar with sex breakdown
if only_aura > 0:
    ax4.text(1, only_aura / 2,
             f'{only_aura_fem}F / {only_aura_mal}M',
             ha='center', va='center', color='white',
             fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e',
                       edgecolor=ALERT_COLOR, alpha=0.9))

ax4.set_ylabel('Number of Patients', color='white', fontsize=11)
ax4.set_title('Diagnosis Outcomes for Actual Positive Cases\n"Rescued" = caught by Aura, missed by Traditional',
              color='white', fontsize=12, fontweight='bold')
ax4.tick_params(colors='white')
ax4.spines[['top','right']].set_visible(False)
for s in ['left','bottom']: ax4.spines[s].set_color('#444')
ax4.grid(True, alpha=0.1, color='white', axis='y')

# ── Super title ───────────────────────────────────────────────────
total_rescued = only_aura
pct_rescued   = (total_rescued / actual_pos.shape[0]) * 100 if actual_pos.shape[0] > 0 else 0

fig.suptitle(
    f'Population-Level Representation Bias  |  {len(results_df)} Patients\n'
    f'Aura-Twin rescues {total_rescued} missed diagnoses ({pct_rescued:.1f}% of true positives)'
    f'  |  Female mean risk gap: {females["RiskGap"].mean():+.3f}'
    f'  vs  Male: {males["RiskGap"].mean():+.3f}',
    color='white', fontsize=13, fontweight='bold', y=1.02
)

plt.tight_layout()
plt.savefig('population_bias_dashboard.png', dpi=160,
            bbox_inches='tight', facecolor=BG)
plt.show()
print("Saved as population_bias_dashboard.png")

#19
relabeled_idx = df[(df['Diagnosis'] == 0) &
                   (df['Diagnosis_AuraTwin'] == 1)].index

not_relabeled_idx = df[(df['Diagnosis'] == 0) &
                       (df['Diagnosis_AuraTwin'] == 0) &
                       (df['Gender'] == 1)].index

compare_cols = ['MMSE', 'CaregiverStressScore', 'VascularHormonalRisk',
                'CognitiveReserveMask', 'Age', 'HormoneStage']

print("Relabeled women vs non-relabeled women (mean values):")
print("-" * 50)
for col in compare_cols:
    r_mean  = df.loc[relabeled_idx, col].mean()
    nr_mean = df.loc[not_relabeled_idx, col].mean()
    print(f"{col:<28} Relabeled: {r_mean:.2f}  |  Not relabeled: {nr_mean:.2f}")

#19
import matplotlib.pyplot as plt
import pandas as pd

# Get feature importances from both models
# Ensure X_traditional.columns only contains features the model was trained on
# The rf_traditional model was likely trained on features without 'Diagnosis_AuraTwin'
# as it is a target for the Aura-Twin model and should not be a feature for traditional.
trad_features = X_traditional.drop(columns=['Diagnosis_AuraTwin'], errors='ignore').columns
trad_imp = pd.Series(rf_traditional.feature_importances_,
                     index=trad_features).sort_values(ascending=False)

# Ensure X_aura.columns matches the features the rf_aura model was trained on.
# X_aura might contain 'Diagnosis_AuraTwin' if it's a view on df or was re-evaluated.
aura_features = X_aura.drop(columns=['Diagnosis_AuraTwin'], errors='ignore').columns
aura_imp = pd.Series(rf_aura.feature_importances_,
                     index=aura_features).sort_values(ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor('#0f0f1a')
for ax in [ax1, ax2]:
    ax.set_facecolor('#0f0f1a')

# Highlight Aura-Twin exclusive features in orange
aura_exclusive = ['HormoneStage', 'CognitiveReserveMask', 'CaregiverStressScore',
                  'VascularHormonalRisk', 'SocialDeterminantBurden',
                  'APOE_x_HormoneStage', 'APOE_x_Vascular']

top_n = 15
trad_top = trad_imp.head(top_n)
aura_top = aura_imp.head(top_n)

trad_colors = ['#4e9af1' for _ in trad_top.index]
aura_colors = ['#f97316' if f in aura_exclusive else '#4e9af1'
               for f in aura_top.index]

ax1.barh(range(top_n), trad_top.values[::-1],
         color=trad_colors[::-1], alpha=0.85)
ax1.set_yticks(range(top_n))
ax1.set_yticklabels(trad_top.index[::-1], color='white', fontsize=9)
ax1.set_title('Traditional Model\nTop 15 Features',
              color='white', fontsize=12, fontweight='bold')

ax2.barh(range(top_n), aura_top.values[::-1],
         color=aura_colors[::-1], alpha=0.85)
ax2.set_yticks(range(top_n))
ax2.set_yticklabels(aura_top.index[::-1], color='white', fontsize=9)
ax2.set_title('Aura-Twin Model\nTop 15 Features  (orange = female-specific)',
              color='white', fontsize=12, fontweight='bold')

for ax in [ax1, ax2]:
    ax.tick_params(colors='white')
    ax.spines[['top', 'right']].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#444')
    ax.grid(True, alpha=0.1, color='white', axis='x')

fig.suptitle('Feature Importance Comparison — What Each Model Learned',
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=160,
            bbox_inches='tight', facecolor='#0f0f1a')
plt.show()
