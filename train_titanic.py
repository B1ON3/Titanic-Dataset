import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("train.csv")

print(df.head())

print(df.isnull().sum())

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

df.drop(columns=['Cabin'], inplace=True)

label = LabelEncoder()
df['Sex'] = label.fit_transform(df['Sex'])
df['Embarked'] = label.fit_transform(df['Embarked'])

scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

print("\nMédia Idade:", df['Age'].mean())
print("Mediana Idade:", df['Age'].median())
print("Moda Idade:", df['Age'].mode()[0])
print("Desvio padrão Idade:", df['Age'].std())

print("\nDistribuição de Sobreviventes:")
print(df['Survived'].value_counts(normalize=True) * 100)

plt.hist(df['Age'], bins=20, edgecolor='black')
plt.title("Distribuição da Idade")
plt.xlabel("Idade (padronizada)")
plt.ylabel("Frequência")
plt.show()

df['Survived'].value_counts().plot.pie(
    autopct='%1.1f%%',
    labels=['Morreu', 'Sobreviveu'],
    colors=['red', 'green']
)
plt.title("Taxa de Sobrevivência")
plt.ylabel("")
plt.show()

sns.scatterplot(x='Age', y='Fare', hue='Survived', data=df, alpha=0.7)
plt.title("Dispersão Idade vs Tarifa (por Sobrevivência)")
plt.show()

sns.boxplot(x='Pclass', y='Age', data=df)
plt.title("Distribuição da Idade por Classe")
plt.show()

sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Sobrevivência por Sexo")
plt.show()

sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Sobrevivência por Classe")
plt.show()


print("\nTaxa de sobrevivência por sexo:")
print(df.groupby('Sex')['Survived'].mean())

print("\nTaxa de sobrevivência por classe:")
print(df.groupby('Pclass')['Survived'].mean())

print("\nTaxa de sobrevivência por porto de embarque:")
print(df.groupby('Embarked')['Survived'].mean())