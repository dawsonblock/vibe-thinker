# vibe-thinker E2E Tests (Cypress)

End-to-end tests for the vibe-thinker web UI. These tests run against a
live server and verify the full HTTP + WebSocket + DOM stack.

## Running

```bash
# 1. Start the web UI server
cd /path/to/vibe-thinker
python run_ui.py --port 8000

# 2. Install Cypress (first time only)
cd tests/e2e
npm install

# 3. Run tests headless
npx cypress run

# 4. Or open the Cypress GUI
npx cypress open
```

## Test files

- `cypress/e2e/health.cy.js` — health and status endpoint smoke tests
- `cypress/e2e/ui.cy.js` — web UI DOM smoke tests (page load, elements visible)
- `cypress/e2e/ask_api.cy.js` — POST /ask endpoint validation tests

## CI integration

These tests are **not** wired into the CI gate matrix. They require:
1. A running vibe-thinker server
2. Node.js + npm installed
3. Cypress binary downloaded

To add to CI, create a workflow that starts the server, runs `npm install`,
and executes `npx cypress run`. See `.github/workflows/optional.yml` for
a template.

## Notes

- Tests use `baseUrl: http://localhost:8000` (configurable in
  `cypress.config.js`).
- The server must have `--no-api-key` or tests must pass the API key
  via headers.
- WebSocket-dependent tests (job submission + result delivery) are
  future work — the current specs test REST endpoints and DOM only.
