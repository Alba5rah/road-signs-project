# =============================================================
# مشروع: الحد من تلف وسرقة اللوحات الإرشادية والتنظيمية على الطرق
# الهدف: التنبؤ بأي اللوحات الأكثر عرضة للتلف أو السرقة
# =============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------------
# 1) توليد البيانات
# ------------------------------------------------------------------
np.random.seed(42)
n = 500

sign_types = ['توقف', 'حد سرعة', 'اتجاه إجباري', 'ممنوع المرور',
              'تحذير منعطف', 'إرشادية (اسم طريق)']
regions = ['حي صناعي', 'حي سكني', 'طريق سريع', 'منطقة تجارية', 'منطقة ريفية']

data = {
    'نوع_اللوحة':               np.random.choice(sign_types, n),
    'المنطقة':                   np.random.choice(regions, n),
    'عمر_اللوحة_بالسنوات':       np.random.randint(1, 15, n),
    'معدل_الجريمة_في_المنطقة':   np.random.uniform(0.1, 9.9, n).round(1),
    'حجم_حركة_المرور_يومياً':    np.random.randint(500, 20000, n),
    'قرب_من_إضاءة':              np.random.choice([0, 1], n, p=[0.4, 0.6]),
    'وجود_كاميرا_مراقبة':        np.random.choice([0, 1], n, p=[0.5, 0.5]),
    'ارتفاع_اللوحة_م':           np.random.uniform(1.5, 5.0, n).round(1),
    'نوع_المادة':                np.random.choice(['معدن', 'ألمنيوم', 'بلاستيك'], n),
    'آخر_صيانة_بالأشهر':         np.random.randint(1, 36, n),
}

df = pd.DataFrame(data)

# حساب احتمال التلف/السرقة بناءً على عوامل منطقية
score = (
    df['معدل_الجريمة_في_المنطقة'] * 0.3 +
    df['عمر_اللوحة_بالسنوات']     * 0.2 +
    df['آخر_صيانة_بالأشهر']       * 0.1 -
    df['قرب_من_إضاءة']             * 1.5 -
    df['وجود_كاميرا_مراقبة']       * 2.0 +
    np.random.normal(0, 0.8, n)
)
df['تلف_أو_سرقة'] = (score > score.mean()).astype(int)

# حفظ البيانات
df.to_csv('road_signs_data.csv', index=False, encoding='utf-8-sig')

# ------------------------------------------------------------------
# 2) استكشاف البيانات
# ------------------------------------------------------------------
print("=" * 60)
print("استكشاف البيانات")
print("=" * 60)
print(f"عدد الصفوف   : {df.shape[0]}")
print(f"عدد الأعمدة  : {df.shape[1]}")
print(f"\nأنواع البيانات:\n{df.dtypes}")
print(f"\nالقيم المفقودة:\n{df.isnull().sum()}")
print(f"\nتوزيع المتغير الهدف (تلف_أو_سرقة):")
print(df['تلف_أو_سرقة'].value_counts())
print(f"نسبة التلف/السرقة: {df['تلف_أو_سرقة'].mean():.1%}")

# ------------------------------------------------------------------
# 3) تجهيز البيانات (Preprocessing)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("تجهيز البيانات")
print("=" * 60)

df_encoded = df.copy()

# تحويل المتغيرات النصية إلى أرقام
le = LabelEncoder()
for col in ['نوع_اللوحة', 'المنطقة', 'نوع_المادة']:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# الميزات والهدف
X = df_encoded.drop(columns=['تلف_أو_سرقة'])
y = df_encoded['تلف_أو_سرقة']

# تقسيم البيانات: 80% تدريب، 20% اختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"حجم بيانات التدريب : {X_train.shape[0]} صف")
print(f"حجم بيانات الاختبار: {X_test.shape[0]} صف")

# ------------------------------------------------------------------
# 4) النموذج: خط الأساس (Baseline)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("النموذج 1: خط الأساس (Most Frequent)")
print("=" * 60)

baseline = DummyClassifier(strategy='most_frequent', random_state=42)
baseline.fit(X_train, y_train)
y_pred_baseline = baseline.predict(X_test)

acc_baseline = accuracy_score(y_test, y_pred_baseline)
f1_baseline  = f1_score(y_test, y_pred_baseline, zero_division=0)
print(f"الدقة (Accuracy): {acc_baseline:.4f}")
print(f"F1-Score        : {f1_baseline:.4f}")

# ------------------------------------------------------------------
# 5) النموذج 2: شجرة القرار
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("النموذج 2: شجرة القرار (Decision Tree)")
print("=" * 60)

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

acc_dt = accuracy_score(y_test, y_pred_dt)
f1_dt  = f1_score(y_test, y_pred_dt)
print(f"الدقة (Accuracy): {acc_dt:.4f}")
print(f"F1-Score        : {f1_dt:.4f}")
print(f"\nتقرير التصنيف:\n{classification_report(y_test, y_pred_dt, target_names=['سليم','تلف/سرقة'])}")

# ------------------------------------------------------------------
# 6) النموذج 3: Random Forest (النموذج الرئيسي)
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("النموذج 3: الغابة العشوائية (Random Forest)")
print("=" * 60)

rf = RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf  = f1_score(y_test, y_pred_rf)
print(f"الدقة (Accuracy): {acc_rf:.4f}")
print(f"F1-Score        : {f1_rf:.4f}")
print(f"\nتقرير التصنيف:\n{classification_report(y_test, y_pred_rf, target_names=['سليم','تلف/سرقة'])}")

# ------------------------------------------------------------------
# 7) مقارنة النتائج
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("مقارنة النماذج")
print("=" * 60)

results = pd.DataFrame({
    'النموذج': ['خط الأساس (Most Frequent)', 'شجرة القرار', 'الغابة العشوائية'],
    'الدقة (Accuracy)': [acc_baseline, acc_dt, acc_rf],
    'F1-Score': [f1_baseline, f1_dt, f1_rf],
})
print(results.to_string(index=False))

# ------------------------------------------------------------------
# 8) أهمية المتغيرات
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("أهمية المتغيرات (Feature Importance) - الغابة العشوائية")
print("=" * 60)

feat_imp = pd.Series(rf.feature_importances_, index=X.columns)
feat_imp = feat_imp.sort_values(ascending=False)
print(feat_imp.round(4))

# ------------------------------------------------------------------
# 9) قراءة أمينة للأخطاء
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("قراءة أمينة للأخطاء")
print("=" * 60)
print("مصفوفة الارتباك (Random Forest):")
cm = confusion_matrix(y_test, y_pred_rf)
print(f"  سليم  - توقع سليم     : {cm[0,0]}")
print(f"  سليم  - توقع تلف/سرقة : {cm[0,1]}  ← إنذار كاذب")
print(f"  تلف   - توقع سليم     : {cm[1,0]}  ← خطأ خطير (فاتت السرقة)")
print(f"  تلف   - توقع تلف/سرقة : {cm[1,1]}")
print(f"""
ملاحظات:
- النموذج يصل إلى دقة {acc_rf:.1%} على بيانات الاختبار مقارنة بـ {acc_baseline:.1%} لخط الأساس.
- البيانات اصطناعية (محاكاة)؛ في الواقع يجب استخدام بيانات حقيقية من الجهات المعنية.
- القرار النهائي لتحديد اللوحات المعرضة للخطر يبقى بيد الإنسان،
  والنموذج أداة مساعدة للتحديد المبكر فقط.
""")
