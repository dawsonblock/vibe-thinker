/**
 * Cypress configuration for vibe-thinker web UI e2e tests.
 *
 * Usage:
 *   1. Start the web UI:  python run_ui.py --port 8000
 *   2. Install Cypress:   cd tests/e2e && npm install cypress
 *   3. Run tests:         npx cypress run
 *   4. Open GUI:          npx cypress open
 *
 * This is NOT wired into the CI gate matrix — it requires a running
 * server and npm/cypress installation. Run manually for web UI
 * regression testing.
 */
const { defineConfig } = require("cypress");

module.exports = defineConfig({
  e2e: {
    baseUrl: "http://localhost:8000",
    specPattern: "cypress/e2e/**/*.cy.js",
    supportFile: "cypress/support/e2e.js",
    viewportWidth: 1280,
    viewportHeight: 720,
    defaultCommandTimeout: 10000,
    video: false,
    screenshotOnRunFailure: true,
    setupNodeEvents(on, config) {
      // Future: register tasks for seed data, audit log inspection, etc.
      return config;
    },
  },
});
