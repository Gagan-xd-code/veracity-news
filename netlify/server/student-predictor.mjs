import { readFileSync } from "node:fs";
import { join } from "node:path";

const model = JSON.parse(readFileSync(join(import.meta.dirname, "student-model.json"), "utf8"));
const limitScore = (score) => Math.max(0, Math.min(100, score));
const rounded = (value, digits) => Math.round(value * 10 ** digits) / 10 ** digits;
const featureKeys = new Set(model.features.map(({ key }) => key));

export function predictStudent(values) {
  if (!values || typeof values !== "object" || Array.isArray(values) || Object.keys(values).some((key) => !featureKeys.has(key))) {
    return { error: "Provide only the six academic input fields." };
  }

  const factors = [];
  let rawScore = model.referenceScore;
  for (const { key, label, max, integer, transform, reference, weight } of model.features) {
    const value = values[key];
    if (!Number.isFinite(value) || value < 0 || value > max || (integer && !Number.isInteger(value))) {
      return { field: key, error: `${label} must be between 0 and ${max}${integer ? " and be a whole number" : ""}.` };
    }
    const effect = ((transform === "log1p" ? Math.log1p(value) : value) - reference) * weight;
    rawScore += effect;
    factors.push({ key, label, effect: rounded(effect, 2) });
  }

  const estimate = limitScore(rawScore);
  const score = rounded(estimate, 1);
  return {
    score,
    grade: model.grades.find(([cutoff]) => score >= cutoff)[1],
    range: {
      low: rounded(limitScore(estimate - model.interval.radius), 1),
      high: rounded(limitScore(estimate + model.interval.radius), 1),
      level: model.interval.level,
    },
    referenceScore: rounded(model.referenceScore, 1),
    factors: factors.sort((first, second) => Math.abs(second.effect) - Math.abs(first.effect)),
    modelVersion: model.version,
    dataKind: model.dataKind,
  };
}
