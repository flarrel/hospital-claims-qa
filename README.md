# Hospital Claims QA

A local question and review tool for Indonesian hospital claims. It pairs structured claim queries with source passages for insurance and coding questions.

The demo uses generated claim and encounter records. Claims, code-review flags, and readmission results in the demo are simulated. Policy references come from public guidance.

## Runtime setup

On Apple Silicon macOS with Python 3.12, run:

```sh
./scripts/bootstrap
```

The bootstrap installs Python packages, Node and TypeScript, llama.cpp, two local language models, and an embedding model into a working directory next to the checkout. Pass an explicit directory as the first argument to use a different location.
