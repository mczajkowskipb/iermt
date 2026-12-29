"""scikit-learn style estimators: batch (IERMTClassifier) and incremental (IERMTStream)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_consistent_length, check_is_fitted, column_or_1d

from .learner import IERMTLearner
from .relations import votes
from .screen import fit_screen

MODES = {
    "cold": "cold_start",
    "cold_replay": "cold_replay",
    "persistent": "persistent_memory",
    "persistent_replay": "persistent_memory_replay",
    "pop_only": "persistent",  # persistent population without stamps or archive (a warm start, see learner_options)
}


def _matrix(X):
    return check_array(X, dtype=np.float64, ensure_all_finite=False, ensure_min_features=2)


def _group_folds(y, groups, seed):
    """Three class-stratified folds that keep the rows of a patient together; None if every row is its own patient."""
    n = len(np.unique(groups))
    if n == len(groups):
        return None
    if n == 1:
        raise ValueError("Grouped fitness needs at least two patients")
    if n == 2:                                   # leave one patient out
        return np.unique(groups, return_inverse=True)[1].ravel().astype(np.int32)
    folds = np.zeros(len(y), np.int32)
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(cv.split(y, y, groups)):
        folds[test] = i
    return folds


class IERMTClassifier(ClassifierMixin, BaseEstimator):
    """Relational decision tree fitted once. The defaults are the fixed recipe of the article.

    Parameters
    ----------
    alpha_size : penalty per internal node.
    max_generations, min_generations, patience : the search stops after ``patience`` generations
        without improvement, not before ``min_generations`` and at ``max_generations`` at the latest.
        ``patience=None`` runs exactly ``max_generations``.
    population : number of trees.
    max_candidates : inputs kept by the training-only ANOVA screen.
    arities : allowed numbers of comparisons per node (subset of 1, 3, 5).
    random_state : nonnegative integer.
    learner_options : optional dict of advanced options passed to the learner (transfer experiments): ``carry_pairs``,
        ``use_stamps``, ``use_archive``, ``leaf_decay``, ``warm_max_steps`` and the EXPERIMENTAL, default-off ``tether``
        (continuity-regularised warm start; supported without fitness stamps, its penalty is never stored in them) and ``keep_margin``
        (conservative replacement of the received tree), see README.
    """

    mode = "cold"

    def __init__(self, alpha_size=0.005, max_generations=20000, min_generations=500, patience=50, population=50,
                 max_candidates=400, arities=(1, 3, 5), random_state=42001, learner_options=None):
        self.learner_options = learner_options
        self.alpha_size = alpha_size
        self.max_generations = max_generations
        self.min_generations = min_generations
        self.patience = patience
        self.population = population
        self.max_candidates = max_candidates
        self.arities = arities
        self.random_state = random_state

    def _check_parameters(self, n_classes):
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, (int, np.integer)) or self.random_state < 0:
            raise ValueError("random_state must be a nonnegative integer")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if not 2 <= n_classes <= 256:
            raise ValueError("The first block must hold 2 to 256 classes")
        if "replay" in self.mode and n_classes > 64:
            raise ValueError("64 replay slots cannot represent every class")
        if self.population < 3 or self.max_generations < 1 or not 2 <= self.max_candidates <= 65535:
            raise ValueError("Require population >= 3, max_generations >= 1 and max_candidates in 2..65535")
        if not self.arities or not set(self.arities) <= {1, 3, 5}:
            raise ValueError("arities must be a nonempty subset of (1, 3, 5)")

    def _make_learner(self, p, c):
        learner = IERMTLearner(mode=MODES[self.mode], P=p, n_classes=c, pop_size=self.population,
                                n_gen=self.max_generations, alpha_size=self.alpha_size, seed=int(self.random_state), **(self.learner_options or {}))
        learner.patience, learner.min_gen, learner.arities = self.patience, self.min_generations, tuple(self.arities)
        return learner

    def fit(self, X, y, groups=None, feature_map=None, feature_names=None):
        """Fit on one block. ``groups`` holds patient identifiers when a patient has several rows.

        ``feature_map`` (optional): (columns, medians) received from an earlier model; the screen is then not
        refitted on this block. Default None: the screen is fitted on the block.
        ``feature_names`` (optional): column names for an array input (default: DataFrame columns or x0, x1, ...).
        """
        x, y = _matrix(X), column_or_1d(y)
        check_consistent_length(x, y, groups)
        encoder = LabelEncoder().fit(y)
        c = len(encoder.classes_)
        self._check_parameters(c)
        labels = encoder.transform(y)
        if feature_map is None:
            columns, medians = fit_screen(x, labels, self.max_candidates, c)
        else:
            columns, medians = np.asarray(feature_map[0], dtype=np.int64), np.asarray(feature_map[1], dtype=np.float64)
        p = len(columns)
        if p * (p - 1) // 2 < min(self.arities):
            raise ValueError("Too few varying columns for the requested arities")
        names = np.asarray(getattr(X, "columns", [f"x{i}" for i in range(x.shape[1])]) if feature_names is None else feature_names, str)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate column names")
        learner = self._make_learner(p, c)
        self.encoder_, self.classes_ = encoder, encoder.classes_
        self.columns_, self.medians_ = columns, medians
        self.n_features_in_, self.feature_names_in_ = x.shape[1], names
        self.learner_ = learner
        z = x[:, columns]
        self._update(np.where(np.isfinite(z), z, medians), labels, groups)
        return self

    def _update(self, z, labels, groups):
        m = self.learner_
        m.group_folds = None
        if groups is not None:
            groups = np.asarray(groups)
            replayed = m.use_replay and m.replay_y is not None
            yy = np.r_[m.replay_y, labels] if replayed else labels
            gg = np.r_[m.replay_groups, groups] if replayed else groups
            m.group_folds = _group_folds(yy, gg, m.seed + m.k)
        m.groups = groups
        try:
            m.update(z, labels)
        finally:
            m.group_folds = m.groups = None
        self.n_features_used_ = m.panel_genes()

    def _transform(self, X):
        check_is_fitted(self, "learner_")
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_ or (
            hasattr(X, "columns") and not np.array_equal(np.asarray(X.columns, str), self.feature_names_in_)
        ):
            raise ValueError("Feature schema changed")
        z = x[:, self.columns_]
        return np.where(np.isfinite(z), z, self.medians_)

    def predict(self, X):
        return self.classes_[self.learner_result(X)["y_hat"]]

    def predict_proba(self, X):
        return self.learner_result(X)["proba"]

    def learner_result(self, X):
        """Predictions together with path statistics (inputs and comparisons used per row)."""
        return self.learner_.predict(self._transform(X))

    def decision_path(self, X):
        """Return ordered heap node IDs including the terminal leaf per row."""
        z = self._transform(X)
        edges = self.learner_._get_edges()
        nodes = self.learner_.deployed.nodes
        paths = []
        for row in z:
            path = [0]
            while path[-1] in nodes:
                node = nodes[path[-1]]
                total = votes(row[None], edges, node.preds).sum()
                right = int(total > 0) if total else int(node.default_child)
                path.append(2 * path[-1] + 1 + right)
            paths.append(path)
        return paths

    def export_rules(self):
        check_is_fitted(self, "learner_")
        tree = self.learner_.deployed
        probs, prior = tree.compute_posteriors(self.learner_.backoff_m)
        names = self.feature_names_in_[self.columns_]
        edges = self.learner_._get_edges()
        lines = [
            f"Classes {self.classes_.tolist()} | priors {prior.tolist()}",
            "Votes: +1 if true, -1 if reversed, 0 for ties after median imputation",
        ]
        for i in sorted(tree.all_node_ids()):
            if i in tree.nodes:
                node = tree.nodes[i]
                tests = []
                for sid in node.preds:
                    a, b = edges[abs(sid) - 1]
                    if sid < 0:
                        a, b = b, a
                    tests.append(f"{names[a]} > {names[b]}")
                lines.append(
                    f"{i} sum({', '.join(tests)}) negative -> {2*i+1}, positive -> {2*i+2}, zero -> {2*i+1+node.default_child}"
                )
            else:
                p = probs[i]
                k = int(p[1] >= prior[1]) if len(p) == 2 else np.argmax(p / prior)
                lines.append(
                    f"{i} predict {self.classes_[k]} | probabilities {p.tolist()}"
                )
        return "\n".join(lines)

    def relations(self):
        """Set of tested pairs of the deployed tree, as frozensets of two input names."""
        check_is_fitted(self, "learner_")
        names, edges = self.feature_names_in_[self.columns_], self.learner_._get_edges()
        return {frozenset(names[edges[abs(s) - 1]]) for s in self.learner_.active_relations()}


class IERMTStream(IERMTClassifier):
    """Block-incremental learner. The first block fixes the inputs; later blocks update the tree.

    ``mode`` is 'cold' (Restart), 'cold_replay' (Restart+Replay), 'persistent' (Persist), 'persistent_replay'
    (iERMT, default) or 'pop_only' (persistent population without stamps or archive; with fewer trees than the population
    size, for example after receiving one tree, the population is completed by mutation and crossover of the received trees). Group identifiers must keep their meaning across blocks.
    """

    def __init__(self, mode="persistent_replay", alpha_size=0.005, max_generations=20000, min_generations=500,
                 patience=50, population=50, max_candidates=400, arities=(1, 3, 5), random_state=42001, learner_options=None):
        super().__init__(alpha_size, max_generations, min_generations, patience, population, max_candidates, arities, random_state, learner_options)
        self.mode = mode

    def partial_fit(self, X, y, groups=None, feature_map=None, feature_names=None):
        """Update with one labelled block. Every class must be present in the first block.
        ``feature_map`` is only used when the model has not been fitted yet (see ``fit``)."""
        if not hasattr(self, "learner_"):
            return self.fit(X, y, groups, feature_map, feature_names)
        z, labels = self._transform(X), self.encoder_.transform(column_or_1d(y))
        check_consistent_length(z, labels, groups)
        core = self.learner_
        if core.use_replay and core.replay_y is not None:
            keep = min(len(core.replay_y), max(core.n_classes, round(64 * core.k / (core.k + 1))))
            if (core.n_classes == 2 and keep == 64 and np.any(labels == 1)) or (
                core.n_classes > 2 and len(np.unique(labels)) > 64 - keep
            ):
                raise ValueError("The 64-row replay quota cannot cover the incoming classes")
        self._update(z, labels, groups)
        return self
