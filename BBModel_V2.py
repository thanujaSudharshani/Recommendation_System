# -*- coding: utf-8 -*-
"""
Created on Sat Nov 15 20:16:08 2025

@author: 010839
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import warnings 
warnings.filterwarnings('ignore')

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report, 
                            roc_curve, auc, precision_recall_curve)
import json
import pickle
from datetime import datetime

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# STEP 1: DATA LOADING

try:
    df_usage = pd.read_excel('D:/Recomandation/bb_kx_bb_usage.xlsx')
    print(f" BB Usage: {df_usage.shape[0]:,} rows x {df_usage.shape[1]} columns")
    print(f"  Columns: {list(df_usage.columns)}")
    
    df_extra_gb = pd.read_excel('D:/Recomandation/bb_kx_extragb.xlsx')
    print(f" Extra GB: {df_extra_gb.shape[0]:,} rows x {df_extra_gb.shape[1]} columns")
    
    df_payment = pd.read_excel('D:/Recomandation/Payments.xlsx')
    print(f" Payment: {df_payment.shape[0]:,} rows x {df_payment.shape[1]} columns")
    
    df_customer = pd.read_excel('D:/Recomandation/Customer_Details.xlsx')
    print(f" Customer: {df_customer.shape[0]:,} rows x {df_customer.shape[1]} columns")
    
    df_package = pd.read_excel('D:/Recomandation/package_details.xlsx')
    print(f" Package: {df_package.shape[0]:,} rows x {df_package.shape[1]} columns")
    
except Exception as e:
    
    print(f" Error loading datasets: {e}")
    exit(1)


# STEP 2: DATA QUALITY ASSESSMENT


def assess_quality(df, name):
    print(f"\n{name}:")
    print(f"  Total Records: {len(df):,}")
    print(f"  Duplicates: {df.duplicated().sum():,}")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"  Missing Values:")
        for col, count in missing[missing > 0].items():
            pct = (count / len(df) * 100)
            print(f"    • {col}: {count:,} ({pct:.2f}%)")
    else:
        print(f"  No missing values")

assess_quality(df_usage, "BB Usage")
assess_quality(df_extra_gb, "Extra GB")
assess_quality(df_payment, "Payment")
assess_quality(df_customer, "Customer")

# STEP 3: DATA CLEANING


print("\nCleaning BB Usage...")
initial = len(df_usage)
df_usage['packagename_network'].fillna('Unknown', inplace=True)
df_usage['average_upload'].fillna(df_usage['average_upload'].median(), inplace=True)
df_usage['average_download'].fillna(df_usage['average_download'].median(), inplace=True)
df_usage.drop_duplicates(subset=['account_num', 'ym'], keep='first', inplace=True)
print(f"  Removed {initial - len(df_usage):,} duplicates")
print(f"  Final: {len(df_usage):,} records")

print("\nCleaning Extra GB...")
initial = len(df_extra_gb)
df_extra_gb_clean = df_extra_gb[df_extra_gb['event_dtm'].notna()].copy()
df_extra_gb_clean['revenue'].fillna(0, inplace=True)
df_extra_gb_clean['tarrif_name'].fillna('Unknown', inplace=True)
df_extra_gb_clean['gb_amount'].fillna(0, inplace=True)
print(f"  Removed {initial - len(df_extra_gb_clean):,} rows with null event_dtm")
print(f"  Final: {len(df_extra_gb_clean):,} records")

print("\nCleaning Payment...")
df_payment['BSS_TARIFF_RECURRING_NUMBER'].fillna('Unknown', inplace=True)
df_payment.drop_duplicates(subset=['ACCOUNT_NUM', 'SERIAL_NUM'], keep='first', inplace=True)
print(f"  Final: {len(df_payment):,} records")

print("\nCleaning Customer...")
df_customer.drop_duplicates(subset=['ACCOUNT_NUM'], keep='first', inplace=True)
print(f"  Final: {len(df_customer):,} records")

# STEP 4: AGGREGATION & MERGING


print("\nAggregating usage data...")
df_usage_agg = df_usage.groupby('account_num').agg({
    'usage': ['mean', 'sum', 'std', 'max', 'min'],
    'average_upload': 'mean',
    'average_download': 'mean',
    'promotion_integ_id': 'first',
    'packagename_network': 'first',
    'ym': 'count'
}).reset_index()

# IMPORTANT: Flatten column names after aggregation
df_usage_agg.columns = ['account_num', 'usage_mean', 'usage_sum', 'usage_std', 
                        'usage_max', 'usage_min', 'avg_upload', 'avg_download',
                        'promotion_id', 'package_name', 'months_active']
df_usage_agg['usage_std'].fillna(0, inplace=True)
print(f"  {len(df_usage_agg):,} unique customers")

print("\nAggregating extra GB...")
df_extra_agg = df_extra_gb_clean.groupby('account_num').agg({
    'gb_amount': ['sum', 'mean', 'count'],
    'revenue': 'sum'
}).reset_index()
df_extra_agg.columns = ['account_num', 'extra_gb_total', 'extra_gb_avg', 
                        'extra_gb_purchases', 'extra_revenue']
print(f"  {len(df_extra_agg):,} customers with extra GB")

print("\nAggregating payment...")
df_payment_agg = df_payment.groupby('ACCOUNT_NUM').agg({
    'ACCOUNT_PAYMENT_MNY': ['sum', 'mean', 'count', 'std']
}).reset_index()
df_payment_agg.columns = ['account_num', 'payment_total', 'payment_avg', 
                         'payment_count', 'payment_std'
                         ]
df_payment_agg['payment_std'].fillna(0, inplace=True)
print(f"  {len(df_payment_agg):,} customers with payments")


# Start with usage aggregation as main dataframe
df_main = df_usage_agg.copy()

# Merge payment data
df_main = df_main.merge(df_payment_agg, on='account_num', how='left')

# Merge extra GB data
df_main = df_main.merge(df_extra_agg, on='account_num', how='left')

# Fill nulls after merge
df_main.fillna({
    'extra_gb_total': 0, 
    'extra_gb_avg': 0, 
    'extra_gb_purchases': 0,
    'extra_revenue': 0, 
    'payment_count': 0, 
    'payment_std': 0
}, inplace=True)

df_main['payment_total'].fillna(df_main['payment_total'].median(), inplace=True)
df_main['payment_avg'].fillna(df_main['payment_avg'].median(), inplace=True)



# STEP 5: FEATURE ENGINEERING

# Usage features
df_main['usage_volatility'] = df_main['usage_std'] / (df_main['usage_mean'] + 1)
df_main['usage_range'] = df_main['usage_max'] - df_main['usage_min']
df_main['heavy_user'] = (df_main['usage_mean'] > df_main['usage_mean'].quantile(0.75)).astype(int)


# Speed features
df_main['speed_ratio'] = df_main['avg_upload'] / (df_main['avg_download'] + 1)
df_main['total_speed'] = df_main['avg_upload'] + df_main['avg_download']


# Extra GB features
df_main['extra_gb_per_month'] = df_main['extra_gb_total'] / (df_main['months_active'] + 1)
df_main['frequent_buyer'] = (df_main['extra_gb_purchases'] > 3).astype(int)
df_main['extra_gb_ratio'] = df_main['extra_gb_total'] / (df_main['usage_sum'] + 1)


# Payment features
df_main['payment_per_month'] = df_main['payment_total'] / (df_main['months_active'] + 1)
df_main['payment_volatility'] = df_main['payment_std'] / (df_main['payment_avg'] + 1)
df_main['high_spender'] = (df_main['payment_total'] > df_main['payment_total'].quantile(0.75)).astype(int)


# Revenue metrics
df_main['revenue_per_gb'] = df_main['extra_revenue'] / (df_main['extra_gb_total'] + 1)
df_main['total_revenue'] = df_main['payment_total'] + df_main['extra_revenue']
df_main['arpu'] = df_main['total_revenue'] / (df_main['months_active'] + 1)


# Customer segments
def segment_customer(usage):
    if usage < 50: return 'Light'
    elif usage < 150: return 'Medium'
    elif usage < 300: return 'Heavy'
    else: return 'Power'

df_main['usage_segment'] = df_main['usage_mean'].apply(segment_customer)


# Upgrade indicator
df_main['needs_upgrade'] = ((df_main['extra_gb_purchases'] > 2) | 
                            (df_main['usage_mean'] > df_main['usage_mean'].quantile(0.8))).astype(int)



# STEP 6: EDA
print("\n[STEP 6] Exploratory Data Analysis...")
print("-" * 80)

print("\nCalculating statistics...")
numeric_cols = df_main.select_dtypes(include=[np.number]).columns.tolist()
summary_stats = df_main[numeric_cols].describe().T
summary_stats['skewness'] = df_main[numeric_cols].apply(lambda x: skew(x.dropna()))
summary_stats['kurtosis'] = df_main[numeric_cols].apply(lambda x: kurtosis(x.dropna()))
summary_stats['variance'] = df_main[numeric_cols].var()

key_metrics = ['usage_mean', 'avg_download', 'avg_upload', 'payment_total', 'arpu']
print("\nKey Metrics Summary:")
print(summary_stats.loc[key_metrics, ['mean', '50%', 'std', 'skewness', 'kurtosis']])

summary_stats.to_csv('summary_statistics.csv')
print("\n Saved: summary_statistics.csv")

print("\nSegment Distribution:")
segment_dist = df_main['usage_segment'].value_counts()
for seg, cnt in segment_dist.items():
    print(f"  {seg:8s}: {cnt:8,} ({cnt/len(df_main)*100:5.2f}%)")

corr_features = ['usage_mean', 'avg_download', 'payment_total', 'extra_gb_total', 'arpu']
corr_matrix = df_main[corr_features].corr()
print("\nTop Correlations with Usage:")
for feature, corr_val in corr_matrix['usage_mean'].sort_values(ascending=False).items():
    print(f"  {feature:20s}: {corr_val:6.3f}")

# STEP 7: VISUALIZATIONS


fig, axes = plt.subplots(3, 3, figsize=(18, 15))

# Plot 1: Usage Distribution
axes[0,0].hist(df_main['usage_mean'], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0,0].set_title('Usage Distribution', fontweight='bold')
axes[0,0].set_xlabel('Avg Usage (GB)')
axes[0,0].axvline(df_main['usage_mean'].mean(), color='red', linestyle='--', linewidth=2)
axes[0,0].grid(alpha=0.3)
print("  Plot 1: Usage histogram")

# Plot 2: Download Speed
axes[0,1].hist(df_main['avg_download'], bins=50, color='#2ecc71', edgecolor='black', alpha=0.7)
axes[0,1].set_title('Download Speed', fontweight='bold')
axes[0,1].set_xlabel('Speed (Mbps)')
axes[0,1].grid(alpha=0.3)
print("  Plot 2: Download speed")

# Plot 3: Payment Distribution
axes[0,2].hist(df_main['payment_total'], bins=50, color='#e74c3c', edgecolor='black', alpha=0.7)
axes[0,2].set_title('Payment Distribution', fontweight='bold')
axes[0,2].set_xlabel('Total Payment')
axes[0,2].grid(alpha=0.3)
print("  Plot 3: Payment histogram")

# Plot 4: Boxplot by Segment
segment_order = ['Light', 'Medium', 'Heavy', 'Power']
data_seg = [df_main[df_main['usage_segment']==s]['usage_mean'].values for s in segment_order]
bp = axes[1,0].boxplot(data_seg, labels=segment_order, patch_artist=True)
colors = ['#3498db','#2ecc71','#f39c12','#e74c3c']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1,0].set_title('Usage by Segment', fontweight='bold')
axes[1,0].set_ylabel('Avg Usage (GB)')
axes[1,0].grid(alpha=0.3, axis='y')
print("  Plot 4: Boxplot")

# Plot 5: Scatter Usage vs Payment
scatter = axes[1,1].scatter(df_main['usage_mean'], df_main['payment_total'],
                           c=df_main['arpu'], cmap='viridis', alpha=0.5, s=20)
axes[1,1].set_title('Usage vs Payment', fontweight='bold')
axes[1,1].set_xlabel('Usage (GB)')
axes[1,1].set_ylabel('Payment')
plt.colorbar(scatter, ax=axes[1,1], label='ARPU')
axes[1,1].grid(alpha=0.3)
print("  Plot 5: Scatter plot")

# Plot 6: Download vs Upload
axes[1,2].scatter(df_main['avg_download'], df_main['avg_upload'], alpha=0.5, s=20, c='#e67e22')
axes[1,2].set_title('Download vs Upload', fontweight='bold')
axes[1,2].set_xlabel('Download (Mbps)')
axes[1,2].set_ylabel('Upload (Mbps)')
axes[1,2].grid(alpha=0.3)
print("  Plot 6: Speed scatter")

# Plot 7: Correlation Heatmap
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[2,0], 
            center=0, square=True, cbar_kws={'shrink': 0.8})
axes[2,0].set_title('Correlation Matrix', fontweight='bold')
print("  Plot 7: Heatmap")

# Plot 8: Segment Pie Chart
axes[2,1].pie(segment_dist.values, labels=segment_dist.index, autopct='%1.1f%%',
              colors=colors, startangle=90)
axes[2,1].set_title('Segments', fontweight='bold')
print("  Plot 8: Pie chart")

# Plot 9: ARPU by Segment
segment_arpu = df_main.groupby('usage_segment')['arpu'].mean().reindex(segment_order)
axes[2,2].bar(segment_arpu.index, segment_arpu.values, color=colors, edgecolor='black', alpha=0.7)
axes[2,2].set_title('ARPU by Segment', fontweight='bold')
axes[2,2].set_ylabel('Avg ARPU')
axes[2,2].grid(alpha=0.3, axis='y')
print("  Plot 9: ARPU bars")

plt.tight_layout()
plt.savefig('comprehensive_eda.png', dpi=300, bbox_inches='tight')
print("\nSaved: comprehensive_eda.png")
plt.close()

# STEP 8: TARGET VARIABLE

def assign_tier(row):
    usage, extra = row['usage_mean'], row['extra_gb_purchases']
    if usage < 50 and extra == 0: return 'Basic'
    elif usage < 150 and extra <= 1: return 'Standard'
    elif usage < 300 or (usage < 400 and extra <= 2): return 'Premium'
    else: return 'Ultimate'

df_main['recommended_tier'] = df_main.apply(assign_tier, axis=1)

print("\nTier Distribution:")
tier_dist = df_main['recommended_tier'].value_counts()
for tier, cnt in tier_dist.items():
    print(f"  {tier:10s}: {cnt:8,} ({cnt/len(df_main)*100:5.2f}%)")

# STEP 9: PREPARE FOR MODELING


feature_columns = ['usage_mean', 'usage_std', 'usage_max', 'usage_min', 'avg_upload', 
                  'avg_download', 'months_active', 'extra_gb_total', 'extra_gb_purchases',
                  'payment_total', 'payment_avg', 'payment_count', 'usage_volatility',
                  'speed_ratio', 'extra_gb_per_month', 'payment_per_month', 'arpu',
                  'heavy_user', 'frequent_buyer', 'high_spender']

X = df_main[feature_columns].copy()
y = df_main['recommended_tier'].copy()

le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
print(f"Classes: {le_target.classes_}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\nTrain: {X_train.shape[0]:,} samples")
print(f"Test: {X_test.shape[0]:,} samples")
print(f"Train distribution: {np.bincount(y_train)}")
print(f"Test distribution: {np.bincount(y_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled")

# STEP 10: TRAIN XGBOOST


xgb_model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=len(le_target.classes_),
    max_depth=6,
    learning_rate=0.1,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

print("\nTraining...")
xgb_model.fit(X_train_scaled, y_train, verbose=False)
print("Model trained")

y_pred = xgb_model.predict(X_test_scaled)
y_pred_proba = xgb_model.predict_proba(X_test_scaled)

# STEP 11: EVALUATION


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\n=== PERFORMANCE METRICS ===")
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1-Score:  {f1*100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
print("\n=== CONFUSION MATRIX ===")
print(cm)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n=== TOP 10 FEATURES ===")
print(feature_importance.head(10).to_string(index=False))

# STEP 12: MODEL VISUALIZATIONS
print("\n[STEP 12] Creating Model Evaluation Plots...")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0],
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
axes[0,0].set_title('Confusion Matrix', fontweight='bold')
axes[0,0].set_ylabel('Actual')
axes[0,0].set_xlabel('Predicted')
print("  Confusion matrix")

# Feature Importance
top_10 = feature_importance.head(10)
axes[0,1].barh(range(len(top_10)), top_10['importance'].values,
               color='#2ecc71', edgecolor='black', alpha=0.7)
axes[0,1].set_yticks(range(len(top_10)))
axes[0,1].set_yticklabels(top_10['feature'].values)
axes[0,1].set_title('Top 10 Features', fontweight='bold')
axes[0,1].set_xlabel('Importance')
axes[0,1].invert_yaxis()
axes[0,1].grid(alpha=0.3, axis='x')
print("  Feature importance")

# Metrics Bar Chart
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1']
metrics_values = [accuracy, precision, recall, f1]
bars = axes[0,2].bar(metrics_names, metrics_values, 
                     color=['#3498db','#2ecc71','#f39c12','#8b5cf6'],
                     edgecolor='black', alpha=0.7)
axes[0,2].set_ylim([0, 1])
axes[0,2].set_ylabel('Score')
axes[0,2].set_title('Metrics', fontweight='bold')
for i, v in enumerate(metrics_values):
    axes[0,2].text(i, v+0.02, f'{v:.3f}', ha='center', fontweight='bold')
axes[0,2].grid(alpha=0.3, axis='y')
print(" Metrics bar chart")

# Probability Distribution
for i, cls in enumerate(le_target.classes_):
    axes[1,0].hist(y_pred_proba[:,i], bins=30, alpha=0.5, label=cls, edgecolor='black')
axes[1,0].set_xlabel('Probability')
axes[1,0].set_ylabel('Frequency')
axes[1,0].set_title('Prediction Probabilities', fontweight='bold')
axes[1,0].legend()
axes[1,0].grid(alpha=0.3)
print("  Probability distribution")

# Actual vs Predicted
actual_dist = pd.Series(y_test).value_counts().sort_index()
pred_dist = pd.Series(y_pred).value_counts().sort_index()
x_pos = np.arange(len(le_target.classes_))
width = 0.35
axes[1,1].bar(x_pos-width/2, actual_dist.values, width, label='Actual',
              color='#3498db', edgecolor='black', alpha=0.7)
axes[1,1].bar(x_pos+width/2, pred_dist.values, width, label='Predicted',
              color='#e74c3c', edgecolor='black', alpha=0.7)
axes[1,1].set_xticks(x_pos)
axes[1,1].set_xticklabels(le_target.classes_)
axes[1,1].set_xlabel('Tier')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('Actual vs Predicted', fontweight='bold')
axes[1,1].legend()
axes[1,1].grid(alpha=0.3, axis='y')
print("  Distribution comparison")

# ROC Curves
y_test_bin = label_binarize(y_test, classes=range(len(le_target.classes_)))
for i, cls in enumerate(le_target.classes_):
    fpr, tpr, _ = roc_curve(y_test_bin[:,i], y_pred_proba[:,i])
    roc_auc = auc(fpr, tpr)
    axes[1,2].plot(fpr, tpr, lw=2, label=f'{cls} (AUC={roc_auc:.2f})')
axes[1,2].plot([0,1], [0,1], 'k--', lw=1, label='Random')
axes[1,2].set_xlim([0,1])
axes[1,2].set_ylim([0,1.05])
axes[1,2].set_xlabel('False Positive Rate')
axes[1,2].set_ylabel('True Positive Rate')
axes[1,2].set_title('ROC Curves', fontweight='bold')
axes[1,2].legend(loc='lower right', fontsize=9)
axes[1,2].grid(alpha=0.3)
print("  ROC curves")

plt.suptitle('XGBOOST MODEL EVALUATION', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("\nSaved: model_evaluation.png")
plt.close()

# STEP 13: PR CURVES

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for i, cls in enumerate(le_target.classes_):
    pr, rc, _ = precision_recall_curve(y_test_bin[:,i], y_pred_proba[:,i])
    ax = axes[i//2, i%2]
    ax.plot(rc, pr, lw=3, color='#2ecc71')
    ax.fill_between(rc, pr, alpha=0.2, color='#2ecc71')
    ax.set_xlabel('Recall', fontweight='bold')
    ax.set_ylabel('Precision', fontweight='bold')
    ax.set_title(f'PR Curve: {cls}', fontweight='bold')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(alpha=0.3)
    f1_cls = f1_score(y_test == i, y_pred == i)
    ax.text(0.6, 0.1, f'F1: {f1_cls:.3f}', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    print(f" PR curve for {cls}")

plt.suptitle('PRECISION-RECALL CURVES', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('precision_recall_curves.png', dpi=300, bbox_inches='tight')
print("\n Saved: precision_recall_curves.png")
plt.close()

# STEP 14: SAVE MODELS
print("\n[STEP 14] Saving Models and Results...")
print("-" * 80)

xgb_model.save_model('xgboost_model.json')
