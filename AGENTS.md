# Verity Project Guide

- `public/` is the deployable site. `public/index.html` contains the analyzer and explanatory sections; `public/assets/` holds browser code, styles, illustrations, and the public evaluation report.
- `netlify/server/index.mjs` serves `POST /api/analyze` using the Netlify Server fetch-handler convention. `netlify/server/classifier.mjs` contains tokenization and inference. Static assets are served directly from `public/`, not by the server.
- `training/train.py` fits the headline and article models with scikit-learn. It generates a private compressed weights artifact next to the server entrypoint and a separate public metrics report. Commit those artifacts together after retraining. Do not commit the source CSV.
- Use native ES modules, descriptive identifiers, semantic HTML, and CSS custom properties for shared visual values. Submit exact text to the same-origin API, render output with `textContent`, and keep error and loading messages accessible.
- Keep Python and Node tokenization, dateline stripping, length limits, and TF-IDF behavior aligned. Keep the browser format limits aligned with the API. Use the label mapping and evaluation caveats in the README.
- Never store or log submitted text. Do not frame the classification or its confidence as proof that a news claim is true or false.
