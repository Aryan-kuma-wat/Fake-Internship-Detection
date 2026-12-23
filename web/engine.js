// Browser port of fakejob/text.py, rules.py and model.py.
// tests/test_parity.py checks that both give the same scores and flags.

const REPLACEMENTS = [
  [/<[^<>]{0,200}>/g, " "],
  [/#url_[0-9a-z]+#|https?:\/\/\S+|www\.\S+/g, " xxurl "],
  [/#email_[0-9a-z]+#|[0-9a-z._%+-]+@[0-9a-z.-]+/g, " xxemail "],
  [/#phone_[0-9a-z]+#|\+?[0-9][0-9 ().-]{7,}[0-9]/g, " xxphone "],
  [/(?:[$€£₹]|\brs\.?|\binr|\busd) ?[0-9][0-9,.]*/g, " xxmoney "],
];
const SENTENCE = /(?:(?<!\brs)(?<!\bno)(?<!\bpvt)[.!?]+\s+)|\n+/i;

export function tokenise(text) {
  let out = text.toLowerCase().replace(/[^\x20-\x7e€£₹]+/g, " ");
  for (const [pattern, replacement] of REPLACEMENTS) out = out.replace(pattern, replacement);
  return out.match(/[a-z]{2,}/g) || [];
}

export function buildModel(payload) {
  const weights = new Map(
    payload.terms.map((term, i) => [term, [payload.idf[i], payload.coef[i]]])
  );
  return { ...payload, weights };
}

export function buildRules(payload) {
  return payload.rules.map((rule) => ({
    ...rule,
    patterns: rule.patterns.map((p) => new RegExp(p, "i")),
    unless: rule.unless ? new RegExp(rule.unless, "i") : null,
  }));
}

export function scoreText(text, model) {
  const tokens = tokenise(text);
  const terms = tokens.concat(tokens.slice(1).map((t, i) => `${tokens[i]} ${t}`));
  const counts = new Map();
  for (const t of terms) if (model.weights.has(t)) counts.set(t, (counts.get(t) || 0) + 1);

  let sumOfSquares = 0;
  const values = [];
  for (const [term, n] of counts) {
    const [idf, coef] = model.weights.get(term);
    const value = (1 + Math.log(n)) * idf;
    sumOfSquares += value * value;
    values.push([term, value, coef]);
  }
  const norm = Math.sqrt(sumOfSquares) || 1;
  const parts = values.map(([term, value, coef]) => [term, (value / norm) * coef]);
  return {
    score: parts.reduce((sum, [, c]) => sum + c, model.intercept),
    known: tokens.filter((t) => model.weights.has(t)).length,
    parts,
  };
}

export function findFlags(text, rules) {
  const sentences = text
    .replaceAll("\u2019", "'")
    .replaceAll("\u00a0", " ")
    .split(SENTENCE)
    .map((s) => s.trim())
    .filter(Boolean);
  const flags = [];
  for (const { id, severity, label, advice, patterns, unless } of rules) {
    const evidence = sentences.find(
      (s) => !(unless && unless.test(s)) && patterns.some((p) => p.test(s))
    );
    if (evidence) flags.push({ id, severity, label, advice, evidence });
  }
  return flags;
}

export function analyse(text, model, rules) {
  const { score, known, parts } = scoreText(text, model);
  let band = "low";
  if (known < model.min_known_tokens) band = "too_short";
  else if (score >= model.thresholds.high) band = "high";
  else if (score >= model.thresholds.caution) band = "caution";

  const flags = findFlags(text, rules);
  let verdict = band === "too_short" ? "unknown" : "low";
  if (band === "high" || flags.some((f) => f.severity === "critical")) verdict = "high";
  else if (band === "caution" || flags.length) verdict = "caution";

  parts.sort((a, b) => b[1] - a[1]);
  const topTerms = parts.slice(0, 8).filter(([, c]) => c > 0).map(([t]) => t);
  return { verdict, model: { band, score, known_words: known, top_terms: topTerms }, flags };
}
