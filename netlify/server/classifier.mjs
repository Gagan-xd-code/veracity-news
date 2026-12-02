const url = /(?:https?:\/\/|www\.)\S+/gi;
const dateline = /^\s*[^\n]{0,95}?\((?:reuters|ap|afp|bloomberg)\)\s*[-–—:]\s*/i;
const publisher = /\b(?:reuters|associated press|agence france presse|bloomberg)\b/gi;

export const modes = {
  headline: { maxLength: 500, minWords: 3 },
  article: { maxLength: 12000, minWords: 20 },
};

export function tokenize(text) {
  return text.trim().replace(dateline, "").replace(url, " ").replace(publisher, " ").toLowerCase().match(/[a-z]{2,}/g) ?? [];
}

export function classify(words, model) {
  const counts = new Map();
  let coveredWords = 0;

  function count(term) {
    if (!Object.hasOwn(model.terms, term)) return false;
    counts.set(term, (counts.get(term) ?? 0) + 1);
    return true;
  }

  for (const [index, word] of words.entries()) {
    if (count(word)) coveredWords += 1;
    if (index > 0) count(`${words[index - 1]} ${word}`);
  }
  if (!counts.size) return null;

  let normSquared = 0;
  let weightedScore = 0;
  const contributions = [];

  for (const [term, frequency] of counts) {
    const [idf, coefficient] = model.terms[term];
    const weight = (1 + Math.log(frequency)) * idf;
    const contribution = weight * coefficient;
    normSquared += weight ** 2;
    weightedScore += contribution;
    contributions.push({ term, contribution });
  }

  const margin = model.intercept + weightedScore / Math.sqrt(normSquared);
  const fakeProbability = 1 / (1 + Math.exp(-(model.scale * margin + model.offset)));
  const isFake = fakeProbability >= 0.5;
  const direction = isFake ? Math.sign(model.scale) : -Math.sign(model.scale);
  const signals = contributions
    .filter(({ contribution }) => contribution * direction > 0)
    .sort((first, second) => (second.contribution - first.contribution) * direction)
    .slice(0, 5)
    .map(({ term }) => term);

  return {
    verdict: isFake ? "FAKE" : "REAL",
    confidence: isFake ? fakeProbability : 1 - fakeProbability,
    coverage: coveredWords / words.length,
    signals,
  };
}
