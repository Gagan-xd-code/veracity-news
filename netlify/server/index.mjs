import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { classify, modes, tokenize } from "./classifier.mjs";
import { predictStudent } from "./student-predictor.mjs";

export const config = { path: "/api/*", includedFiles: ["model.json.gz", "student-model.json"] };

const models = JSON.parse(gunzipSync(readFileSync(join(import.meta.dirname, "model.json.gz"))));

function reply(data, status = 200, headers = {}) {
  return Response.json(data, { status, headers: { "Cache-Control": "no-store", ...headers } });
}

async function readBody(request, maxBodyBytes) {
  if (!request.body) return {};
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let body = "";
  let size = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBodyBytes) {
      await reader.cancel();
      return undefined;
    }
    body += decoder.decode(value, { stream: true });
  }
  return JSON.parse(body + decoder.decode());
}

export default async function handle(request) {
  const route = new URL(request.url).pathname;
  if (route !== "/api/analyze" && route !== "/api/student/predict") return reply({ error: "Not found." }, 404);
  const isPrediction = route === "/api/student/predict";
  const maxBodyBytes = isPrediction ? 2048 : 65536;
  if (request.method !== "POST") return reply({ error: isPrediction ? "Use POST to estimate a score." : "Use POST to analyze text." }, 405, { Allow: "POST" });
  if (request.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== "application/json") {
    return reply({ error: "Send a JSON request." }, 415);
  }

  const tooLarge = () => reply({ error: "This submission is too large." }, 413);
  if (Number(request.headers.get("content-length")) > maxBodyBytes) return tooLarge();

  let body;
  try {
    body = await readBody(request, maxBodyBytes);
  } catch {
    return reply({ error: "The request body is not valid JSON." }, 400);
  }
  if (body === undefined) return tooLarge();

  if (isPrediction) {
    const result = predictStudent(body);
    return reply(result, result.error ? 422 : 200);
  }

  const { text, mode } = body ?? {};
  if (typeof mode !== "string" || !Object.hasOwn(modes, mode) || typeof text !== "string") {
    return reply({ error: "Choose headline or article mode and provide text." }, 400);
  }

  const { maxLength, minWords } = modes[mode];
  if (text.length > maxLength) return reply({ error: `Keep the text under ${maxLength.toLocaleString("en-US")} characters.` }, 422);
  const words = tokenize(text);
  if (words.length < minWords) {
    return reply({ error: `Add at least ${minWords} words of English ${mode === "article" ? "article text" : "headline text"}.` }, 422);
  }

  const result = classify(words, models[mode]);
  if (!result) return reply({ error: "The model didn’t recognize enough words. Try a more detailed English headline or article." }, 422);
  return reply({ ...result, mode });
}
