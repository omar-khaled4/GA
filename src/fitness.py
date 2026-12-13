from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def calc_fitness(chromosome, X_train, y_train, alpha=1.0, beta=0.01):
    if len(chromosome) != X_train.shape[1] or any(g not in (0, 1) for g in chromosome):
        raise ValueError('Invalid chromosome')
    selected = [i for i, gene in enumerate(chromosome) if gene == 1]
    if not selected:
        return -1.0
    X = X_train.iloc[:, selected] if hasattr(X_train, 'iloc') else X_train[:, selected]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accuracy = cross_val_score(DecisionTreeClassifier(random_state=42), X, y_train, cv=cv, scoring='accuracy').mean()
    return float(alpha * accuracy - beta * len(selected) / len(chromosome))
