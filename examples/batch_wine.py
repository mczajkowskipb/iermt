"""Batch use on a public data set that ships with scikit-learn (about ten seconds after compilation)."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from iermt import IERMTClassifier
from iermt.metrics import balanced_accuracy

x, y = load_wine(as_frame=True, return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(x, y, stratify=y, random_state=42)
tree = IERMTClassifier(random_state=42001).fit(x_train, y_train)
print(tree.export_rules())
print("path of the first test row:", tree.decision_path(x_test.iloc[:1])[0])
print(f"held-out balanced accuracy: {balanced_accuracy(y_test, tree.predict(x_test)):.3f}")
