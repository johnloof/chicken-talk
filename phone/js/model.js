// Gradient-boosted tree classifier exported from scikit-learn (phone/assets/model.json).

export class Classifier {
  constructor(modelJson) {
    this.classes = modelJson.classes.slice();
    this.baseline = Float64Array.from(modelJson.baseline);
    this.nFeatures = modelJson.n_features;
    this.featureNames = modelJson.feature_names;
    // Typed arrays per tree for fast traversal.
    this.trees = modelJson.trees.map((triple) => triple.map((t) => ({
      f: Int32Array.from(t.f), t: Float64Array.from(t.t), l: Int32Array.from(t.l), r: Int32Array.from(t.r),
      leaf: Uint8Array.from(t.leaf), v: Float64Array.from(t.v),
    })));
  }

  /** Raw scores (log-odds) per class. */
  decision(x) {
    if (x.length !== this.nFeatures) throw new Error(`expected ${this.nFeatures} features, got ${x.length}`);
    const raw = Float64Array.from(this.baseline);
    for (const triple of this.trees) {
      for (let k = 0; k < triple.length; k++) {
        const t = triple[k];
        let i = 0;
        while (!t.leaf[i]) i = x[t.f[i]] <= t.t[i] ? t.l[i] : t.r[i];
        raw[k] += t.v[i];
      }
    }
    return raw;
  }

  predict(x) {
    let raw = this.decision(x);
    if (raw.length === 1 && this.classes.length === 2) raw = Float64Array.from([0, raw[0]]); // binary: log-odds
    let mx = -Infinity;
    for (const v of raw) if (v > mx) mx = v;
    const e = raw.map((v) => Math.exp(v - mx));
    let s = 0;
    for (const v of e) s += v;
    const probabilities = {};
    let best = 0;
    for (let k = 0; k < e.length; k++) {
      e[k] /= s;
      probabilities[this.classes[k]] = e[k];
      if (e[k] > e[best]) best = k;
    }
    return { label: this.classes[best], confidence: e[best], probabilities, proba: Array.from(e) };
  }
}
