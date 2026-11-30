import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# 1. 데이터 수집
df = pd.read_csv('animals.csv', encoding='cp949')
print(df.shape)
print(df['공고번호'].duplicated().sum())

# 2. 전처리
df = df[df['축종'].isin(['개', '고양이'])].copy()
df = df[['축종', '품종', '색상', '성별', '체중',
         '나이', '접수일시', '처리결과']].dropna()
print(df.shape)
# 나이 열은 출생연도이므로 접수연도에서 빼기
df['연령'] = pd.to_datetime(df['접수일시']).dt.year - df['나이']
df = df[df['연령'] >= 0].copy()
df['입양여부'] = (df['처리결과'] == '입양').astype(int)
print(df['입양여부'].value_counts())
print(df.groupby('축종')['입양여부'].mean())
df = df.drop(columns=['나이', '접수일시', '처리결과'])
df = pd.get_dummies(df, columns=['축종', '품종', '색상', '성별'], dtype=int)
print(df.shape)

# 3. 랜덤포레스트 분석
X = df.drop(columns=['입양여부'])
y = df['입양여부']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 4. 평가
print('학습/평가:', X_train.shape, X_test.shape)
print('학습 정확도:', model.score(X_train, y_train))
print('기준 정확도:', y_test.value_counts(normalize=True).max())
print('정확도:', accuracy_score(y_test, y_pred))
print('정밀도:', precision_score(y_test, y_pred))
print('재현율:', recall_score(y_test, y_pred))
print('F1:', f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
    display_labels=['Not adopted', 'Adopted'], cmap='Blues')
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
