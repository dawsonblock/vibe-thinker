/// <reference types="cypress" />

describe("Web UI smoke tests", () => {
  beforeEach(() => {
    cy.visit("/");
  });

  it("loads the main page with title", () => {
    cy.title().should("eq", "vibe-thinker");
  });

  it("shows the query input and submit button", () => {
    cy.get("#query-input").should("be.visible");
    cy.get("#submit-btn").should("be.visible").and("contain", "Submit");
  });

  it("shows the connection status pill", () => {
    cy.get("#conn-status").should("be.visible");
  });

  it("shows the route selector with options", () => {
    cy.get("#route-select").should("be.visible");
    cy.get("#route-select option").should("have.length.at.least", 1);
  });

  it("shows the config pill", () => {
    cy.get("#config-pill").should("be.visible");
  });
});
