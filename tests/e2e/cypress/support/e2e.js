// Cypress support file — loaded before every spec.
// Add global hooks, custom commands, or overrides here.

// Custom command: submit a query and wait for the result.
Cypress.Commands.add("submitQuery", (query) => {
  cy.get("#query-input").clear().type(query);
  cy.get("#submit-btn").click();
});

// Custom command: wait for a job to complete (status becomes "done").
Cypress.Commands.add("waitForJobComplete", (timeout = 30000) => {
  cy.get("#query-results", { timeout }).should("contain", "done");
});

// Custom command: check that the API key auth is active.
Cypress.Commands.add("requireApiKey", (key) => {
  cy.request({
    url: "/api/status",
    headers: { "X-API-Key": key },
  });
});
